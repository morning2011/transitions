try:
    from builtins import object
except ImportError:
    pass

from transitions import Machine, MachineError
from unittest import TestCase

import gc
import weakref
import threading


class Dummy(object):
    pass


class TestTransitionsAddRemove(TestCase):

    def test_garbage_collection(self):

        states = ['A', 'B', 'C', 'D', 'E', 'F']
        machine = Machine(model=[], states=states, initial='A', name='Test Machine')
        machine.add_transition('advance', 'A', 'B')
        machine.add_transition('advance', 'B', 'C')
        machine.add_transition('advance', 'C', 'D')

        s1 = Dummy()
        s2 = Dummy()

        s2_collected = threading.Event()
        s2_proxy = weakref.proxy(s2, lambda _: s2_collected.set())

        machine.add_model([s1, s2])

        self.assertTrue(s1.is_A())
        self.assertTrue(s2.is_A())
        s1.advance()

        self.assertTrue(s1.is_B())
        self.assertTrue(s2.is_A())

        self.assertFalse(s2_collected.is_set())
        machine.remove_model(s2)
        del s2
        gc.collect()
        self.assertTrue(s2_collected.is_set())

        s3 = Dummy()
        machine.add_model(s3)
        s3.advance()
        s3.advance()
        self.assertTrue(s3.is_C())

    def test_add_model_initial_state(self):
        states = ['A', 'B', 'C', 'D', 'E', 'F']
        machine = Machine(model=[], states=states, initial='A', name='Test Machine')
        machine.add_transition('advance', 'A', 'B')
        machine.add_transition('advance', 'B', 'C')
        machine.add_transition('advance', 'C', 'D')

        s1 = Dummy()
        s2 = Dummy()
        s3 = Dummy()

        machine.add_model(s1)
        machine.add_model(s2, initial='B')
        machine.add_model(s3, initial='C')

        s1.advance()
        s2.advance()
        s3.advance()

        self.assertTrue(s1.is_B())
        self.assertTrue(s2.is_C())
        self.assertTrue(s3.is_D())

    def test_add_model_no_initial_state(self):
        states = ['A', 'B', 'C', 'D', 'E', 'F']
        machine = Machine(model=[], states=states, name='Test Machine', initial=None)
        machine.add_transition('advance', 'A', 'B')
        machine.add_transition('advance', 'B', 'C')
        machine.add_transition('advance', 'C', 'D')

        s1 = Dummy()
        s2 = Dummy()
        s3 = Dummy()

        with self.assertRaises(ValueError):
            machine.add_model(s1)
        machine.add_model(s1, initial='A')
        machine.add_model(s2, initial='B')
        machine.add_model(s3, initial='C')

        s1.advance()
        s2.advance()
        s3.advance()

        self.assertTrue(s1.is_B())
        self.assertTrue(s2.is_C())
        self.assertTrue(s3.is_D())


class TestTransitionRemoval(TestCase):
    """Tests the approval workflow in which individual source/dest combinations
    of a trigger can be taken offline while the remaining candidate edges, the
    corresponding model callable and the event itself keep working.
    """

    def setUp(self):
        self.states = ['A', 'B', 'C', 'D']
        self.model = Dummy()
        self.machine = Machine(model=self.model, states=self.states, initial='A')

    def _edges(self, trigger='go'):
        return sorted((transition.source, transition.dest)
                      for transition in self.machine.get_transitions(trigger))

    def test_remove_one_of_several_destinations(self):
        """Taking one destination offline keeps every other edge sharing the
        same source and leaves the trigger callable on the model."""
        self.machine.add_transition('go', 'A', 'B')
        self.machine.add_transition('go', 'A', 'C')
        self.machine.add_transition('go', 'A', 'D')

        self.machine.remove_transition('go', source='A', dest='C')

        # the retained candidate edges are exactly the approved combinations
        self.assertEqual(self._edges(), [('A', 'B'), ('A', 'D')])
        # the event and the model callable survive the partial removal
        self.assertIn('go', self.machine.events)
        self.assertTrue(hasattr(self.model, 'go'))
        self.assertTrue(hasattr(self.model, 'may_go'))
        # the model callable still executes the remaining edge
        self.assertTrue(self.model.go())
        self.assertEqual(self.model.state, 'B')
        # the revoked destination cannot be reached through this trigger
        self.assertNotIn(('A', 'C'), self._edges())

    def test_remove_one_of_several_sources(self):
        """Taking one source offline keeps every other edge sharing the same
        destination; the trigger still works from the retained sources."""
        self.machine.add_transition('go', 'A', 'D')
        self.machine.add_transition('go', 'B', 'D')
        self.machine.add_transition('go', 'C', 'D')

        self.machine.remove_transition('go', source='B', dest='D')

        # the retained candidate edges keep their sources A and C
        self.assertEqual(self._edges(), [('A', 'D'), ('C', 'D')])
        # the trigger remains bound to the model
        self.assertIn('go', self.machine.events)
        self.assertTrue(hasattr(self.model, 'go'))
        # the retained source A can still trigger the transition
        self.assertTrue(self.model.go())
        self.assertEqual(self.model.state, 'D')
        # the revoked source B no longer offers the trigger
        self.model.to_B()
        self.assertFalse(self.model.may_go())
        with self.assertRaises(MachineError):
            self.model.go()
        self.assertEqual(self.model.state, 'B')
        # the other retained source C still works
        self.model.to_C()
        self.assertTrue(self.model.may_go())
        self.assertTrue(self.model.go())
        self.assertEqual(self.model.state, 'D')

    def test_remove_last_edge_unbinds_trigger(self):
        """Removing the last remaining edge removes the event from the machine
        and deletes the trigger callable from all assigned models."""
        other_model = Dummy()
        self.machine.add_model(other_model)
        self.machine.add_transition('go', 'A', 'B')

        self.machine.remove_transition('go', source='A', dest='B')

        # no candidate edge and no event are left
        self.assertEqual(self._edges(), [])
        self.assertNotIn('go', self.machine.events)
        # the callable has been removed from every model, not only one of them
        self.assertFalse(hasattr(self.model, 'go'))
        self.assertFalse(hasattr(other_model, 'go'))

    def test_readd_after_revocation(self):
        """A revoked source/dest combination can be approved again; re-adding
        it recreates the event, the model callable and the transition."""
        self.machine.add_transition('go', 'A', 'B')
        self.machine.remove_transition('go', source='A', dest='B')
        self.assertFalse(hasattr(self.model, 'go'))
        self.assertNotIn('go', self.machine.events)

        # approve the combination again after its revocation
        self.machine.add_transition('go', 'A', 'B')

        self.assertEqual(self._edges(), [('A', 'B')])
        self.assertIn('go', self.machine.events)
        self.assertTrue(hasattr(self.model, 'go'))
        self.assertTrue(self.model.may_go())
        self.assertTrue(self.model.go())
        self.assertEqual(self.model.state, 'B')

    def test_readd_partially_removed_edge(self):
        """Re-adding an edge that was taken offline alongside retained edges
        restores the full set of candidate edges."""
        self.machine.add_transition('go', 'A', 'B')
        self.machine.add_transition('go', 'A', 'C')
        self.machine.remove_transition('go', source='A', dest='C')
        self.assertEqual(self._edges(), [('A', 'B')])

        # the trigger stays callable while the edge is offline
        self.assertTrue(hasattr(self.model, 'go'))

        # approve the offline combination again
        self.machine.add_transition('go', 'A', 'C')

        self.assertEqual(self._edges(), [('A', 'B'), ('A', 'C')])
        self.assertIn('go', self.machine.events)
        self.assertTrue(hasattr(self.model, 'go'))
        # the first matching edge (A -> B) is executed by the trigger
        self.assertTrue(self.model.go())
        self.assertEqual(self.model.state, 'B')
