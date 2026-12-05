"""Tests for attaching more than one state machine to the very same business object.

Two machines installed on one model have to coexist. Each of them is configured with
its own ``model_attribute`` so the current state of the two flows is stored in
independent attributes. Because both flows share the model instance they can also
generate very similar convenience method names (``go``, ``to_A``, ``is_A`` ...).
The tests below make sure that:

* the method override policy (``model_override``) behaves as documented for both the
  default "first binding wins" strategy and the explicit override strategy,
* unbinding a model from one machine (``remove_model``) neither breaks state reads of
  the other machine nor removes the stale trigger methods left on the model,
* the two state attributes are updated strictly independently of each other,
* colliding names are handled while names prefixed with the explicit
  ``model_attribute`` do not collide at all.
"""

try:
    from builtins import object
except ImportError:
    pass

import gc
import weakref
from unittest import TestCase

from transitions import Machine
from transitions.extensions import HierarchicalMachine
from transitions.extensions.nesting import NestedState


class DualStateModel(object):
    """A business object carrying two independent state attributes."""

    def __init__(self):
        self.order_state = None
        self.payment_state = None
        self.events = []

    # a dynamic callback whose name collides between the two flows because both
    # machines happen to have a state named 'B'
    def on_enter_B(self):
        self.events.append('enter_B')


def build_two_machines(model, **machine_kwargs):
    """Install an 'order' flow and a 'payment' flow on the same model.

    Both flows deliberately share state names ('A'/'B') and a trigger name ('go')
    so that every generic convenience method they generate collides.
    """
    order_machine = Machine(
        model, states=['A', 'B'], initial='A', model_attribute='order_state',
        transitions=[{'trigger': 'go', 'source': 'A', 'dest': 'B'}],
        **machine_kwargs)
    payment_machine = Machine(
        model, states=['A', 'B'], initial='B', model_attribute='payment_state',
        transitions=[{'trigger': 'go', 'source': 'B', 'dest': 'A'}],
        **machine_kwargs)
    return order_machine, payment_machine


class TestMultipleMachinesPerModel(TestCase):

    def test_initial_states_are_written_to_independent_attributes(self):
        model = DualStateModel()
        order_machine, payment_machine = build_two_machines(model)

        self.assertEqual(model.order_state, 'A')
        self.assertEqual(model.payment_state, 'B')
        self.assertEqual(order_machine.get_model_state(model).name, 'A')
        self.assertEqual(payment_machine.get_model_state(model).name, 'B')

    def test_state_attributes_are_updated_independently(self):
        model = DualStateModel()
        order_machine, payment_machine = build_two_machines(model)

        # moving the order flow must not touch the payment flow
        self.assertTrue(model.go())
        self.assertEqual(model.order_state, 'B')
        self.assertEqual(model.payment_state, 'B')

        # the payment flow has its own explicitly prefixed auto transition
        self.assertTrue(model.to_payment_state_A())
        self.assertEqual(model.payment_state, 'A')
        self.assertEqual(model.order_state, 'B')

        # and back again, still no cross-talk
        self.assertTrue(model.to_order_state_A())
        self.assertTrue(model.to_payment_state_B())
        self.assertEqual(model.order_state, 'A')
        self.assertEqual(model.payment_state, 'B')

        # each machine only sees its own attribute when reading state
        self.assertTrue(order_machine.is_state('A', model))
        self.assertTrue(payment_machine.is_state('B', model))

    def test_prefixed_state_checks_do_not_collide(self):
        model = DualStateModel()
        build_two_machines(model)

        # is_<model_attribute>_<state> helpers are unique per flow
        self.assertTrue(model.is_order_state_A())
        self.assertFalse(model.is_order_state_B())
        self.assertTrue(model.is_payment_state_B())
        self.assertFalse(model.is_payment_state_A())

        model.to_order_state_B()
        model.to_payment_state_A()

        self.assertTrue(model.is_order_state_B())
        self.assertTrue(model.is_payment_state_A())
        # the two predicates must never answer for the other flow
        self.assertFalse(model.is_order_state_A())
        self.assertFalse(model.is_payment_state_B())

    def test_prefixed_auto_transitions_do_not_collide(self):
        model = DualStateModel()
        build_two_machines(model)

        self.assertTrue(hasattr(model, 'to_order_state_A'))
        self.assertTrue(hasattr(model, 'to_order_state_B'))
        self.assertTrue(hasattr(model, 'to_payment_state_A'))
        self.assertTrue(hasattr(model, 'to_payment_state_B'))

        # generic to_<state> names cannot be attributed to either flow unambiguously,
        # hence the second machine must not bind them at all
        self.assertFalse(hasattr(model, 'to_A'))
        self.assertFalse(hasattr(model, 'to_B'))

    def test_colliding_trigger_keeps_first_binding_and_warns(self):
        model = DualStateModel()
        order_machine, payment_machine = build_two_machines(model)

        # the second installation logs every skipped generic binding instead of
        # silently overwriting the methods owned by the first machine
        with self.assertLogs('transitions.core', level='WARNING') as logs:
            Machine(
                model, states=['A', 'B'], initial='B', model_attribute='extra_state',
                transitions=[{'trigger': 'go', 'source': 'B', 'dest': 'A'}])
        skipped = [record.getMessage().split("'")[1] for record in logs.records]
        self.assertIn('trigger', skipped)
        self.assertIn('may_trigger', skipped)
        self.assertIn('go', skipped)
        self.assertIn('may_go', skipped)

        # 'go' remains the order flow's trigger: it is valid in state A and has no
        # transition once the order flow reached B
        self.assertTrue(model.may_go())
        model.go()
        self.assertFalse(model.may_go())

        # the payment flow's colliding 'go' (B -> A) is shadowed and can never be
        # reached through the shared model method
        self.assertEqual(model.payment_state, 'B')

        # the machine itself can still trigger its own event directly
        self.assertTrue(payment_machine.events['go'].trigger(model))
        self.assertEqual(model.payment_state, 'A')

    def test_shared_dynamic_callback_fires_for_each_flow(self):
        model = DualStateModel()
        build_two_machines(model)

        model.go()                       # order flow enters B
        model.to_payment_state_A()       # payment flow leaves B, no enter callback
        model.to_payment_state_B()       # payment flow enters B again

        # both machines discovered the same on_enter_B method on the model
        self.assertEqual(model.events, ['enter_B', 'enter_B'])
        # while the two state attributes still progressed independently
        self.assertEqual(model.order_state, 'B')
        self.assertEqual(model.payment_state, 'B')


class TestModelOverridePolicy(TestCase):

    def test_model_override_replaces_user_defined_methods(self):
        class StrictModel(object):
            def __init__(self):
                self.order_state = None
                self.payment_state = None

            def go(self):
                raise RuntimeError('user defined go must be replaced')

            def is_order_state_A(self):
                return 'user defined state check must be replaced'

            def to_payment_state_B(self):
                raise RuntimeError('user defined auto transition must be replaced')

        model = StrictModel()
        order_machine, payment_machine = build_two_machines(model, model_override=True)

        # every pre-existing user method is replaced by the machine binding;
        # 'go' is shared by both flows and ends up owned by the payment machine
        self.assertTrue(model.is_order_state_A())
        self.assertTrue(model.go())
        self.assertEqual(model.payment_state, 'A')

        # declared auto transitions are replaced and drive their own flow only
        model.to_payment_state_B()
        self.assertEqual(model.payment_state, 'B')
        self.assertEqual(model.order_state, 'A')

        # convenience methods that were neither declared on the model nor
        # bound by a machine stay unavailable instead of being added silently
        self.assertFalse(hasattr(model, 'to_order_state_B'))
        self.assertFalse(hasattr(model, 'is_payment_state_A'))
        self.assertFalse(hasattr(model, 'is_order_state_B'))

    def test_model_override_last_machine_wins_on_collision(self):
        class StrictModel(object):
            def __init__(self):
                self.order_state = None
                self.payment_state = None

            def go(self):
                raise RuntimeError('user defined go must be replaced')

        model = StrictModel()
        order_machine, payment_machine = build_two_machines(model, model_override=True)

        # With model_override=True every machine overwrites existing bindings, so
        # the colliding 'go' ends up owned by the payment machine (last one wins),
        # whereas the user defined method has been replaced as well.
        self.assertTrue(model.go())
        self.assertEqual(model.payment_state, 'A')
        self.assertEqual(model.order_state, 'A')

        # the first machine's event is still reachable through the machine itself
        self.assertTrue(order_machine.events['go'].trigger(model))
        self.assertEqual(model.order_state, 'B')

        # adding yet another machine with the same trigger overwrites the binding
        # again without a skip warning since overriding is the configured policy
        third_machine = Machine(
            model, states=['A', 'B'], initial='A', model_attribute='third_state',
            transitions=[{'trigger': 'go', 'source': 'A', 'dest': 'B'}],
            model_override=True)
        self.assertEqual(model.third_state, 'A')
        self.assertTrue(model.go())
        self.assertEqual(model.third_state, 'B')

    def test_default_policy_never_overwrites_existing_user_methods(self):
        class StrictModel(object):
            def __init__(self):
                self.order_state = None
                self.payment_state = None

            def go(self):
                return 'user go'

            def is_order_state_A(self):
                return 'user check'

        model = StrictModel()
        with self.assertLogs('transitions.core', level='WARNING') as logs:
            order_machine, payment_machine = build_two_machines(model)

        skipped = [record.getMessage().split("'")[1] for record in logs.records]
        self.assertIn('go', skipped)
        self.assertIn('is_order_state_A', skipped)

        # user methods are preserved untouched by the default policy
        self.assertEqual(model.go(), 'user go')
        self.assertEqual(model.is_order_state_A(), 'user check')
        # the state attributes themselves are still managed by the machines
        self.assertEqual(model.order_state, 'A')
        self.assertEqual(model.payment_state, 'B')


class TestRemoveModelWithMultipleMachines(TestCase):

    def test_other_machine_keeps_working_after_unbinding(self):
        model = DualStateModel()
        order_machine, payment_machine = build_two_machines(model)
        order_machine.add_transition('advance_order', 'B', 'A')

        payment_machine.remove_model(model)
        self.assertNotIn(model, payment_machine.models)
        self.assertIn(model, order_machine.models)

        # reading and driving the remaining machine is completely unaffected
        self.assertEqual(order_machine.get_model_state(model).name, 'A')
        self.assertTrue(model.is_order_state_A())
        model.go()
        self.assertEqual(model.order_state, 'B')
        model.advance_order()
        self.assertEqual(model.order_state, 'A')

        # the unbound machine's state attribute keeps its last value and can still
        # be read directly from the model
        self.assertEqual(model.payment_state, 'B')

    def test_stale_triggers_of_unbound_machine_remain_on_model(self):
        model = DualStateModel()
        order_machine, payment_machine = build_two_machines(model)

        payment_machine.remove_model(model)

        # remove_model does not clean up methods: the payment flow's prefixed
        # auto transition is still callable and still writes its own attribute
        self.assertTrue(hasattr(model, 'to_payment_state_A'))
        model.to_payment_state_A()
        self.assertEqual(model.payment_state, 'A')
        # the order attribute must not be touched by the stale trigger
        self.assertEqual(model.order_state, 'A')

    def test_new_states_are_not_bound_after_unbinding(self):
        model = DualStateModel()
        order_machine, payment_machine = build_two_machines(model)

        payment_machine.remove_model(model)
        payment_machine.add_state('C')
        order_machine.add_state('C')

        # only the machine the model is still registered to binds the new helper
        self.assertTrue(hasattr(model, 'is_order_state_C'))
        self.assertFalse(hasattr(model, 'is_payment_state_C'))
        # moving into the freshly added state makes the new helper report True
        model.to_order_state_C()
        self.assertTrue(model.is_order_state_C())
        self.assertEqual(model.order_state, 'C')
        self.assertEqual(model.payment_state, 'B')

    def test_unbound_model_can_be_garbage_collected(self):
        order_machine = Machine(
            model=[], states=['A', 'B'], initial='A', model_attribute='order_state')
        payment_machine = Machine(
            model=[], states=['A', 'B'], initial='B', model_attribute='payment_state')

        model = DualStateModel()
        order_machine.add_model(model)
        payment_machine.add_model(model)

        proxy = weakref.proxy(model)
        payment_machine.remove_model(model)
        order_machine.remove_model(model)
        del model
        gc.collect()

        with self.assertRaises(ReferenceError):
            getattr(proxy, 'order_state')


class TestNestedMachinesPerModel(TestCase):

    def _dot_machine_cls(self):
        class DotNestedState(NestedState):
            separator = '.'

        class DotHierarchicalMachine(HierarchicalMachine):
            state_cls = DotNestedState

        return DotHierarchicalMachine

    def test_two_nested_machines_use_their_own_attributes(self):
        class NestedDualModel(object):
            def __init__(self):
                self.order_state = None
                self.payment_state = None

        model = NestedDualModel()
        order_machine = HierarchicalMachine(
            model,
            states=['A', {'name': 'B', 'children': ['1', '2'], 'initial': '1'}],
            initial='A', model_attribute='order_state')
        payment_machine = HierarchicalMachine(
            model, states=['A', 'B'], initial='B',
            model_attribute='payment_state')

        # generic is_A/is_B and to_<state> names collide and stay with the first
        # machine, while the nested flattening to_B_1 is unique to the order flow
        self.assertTrue(model.is_A())
        self.assertTrue(hasattr(model, 'to_B_1'))
        self.assertEqual(payment_machine.get_model_state(model).name, 'B')

        model.to_B_1()
        self.assertEqual(model.order_state, 'B_1')
        self.assertEqual(model.payment_state, 'B')

        # the payment flow is driven through its machine directly since its
        # colliding generic to_A binding was skipped on the shared model
        payment_machine.set_state('A', model)
        self.assertEqual(model.payment_state, 'A')
        self.assertEqual(model.order_state, 'B_1')
        payment_machine.set_state('B', model)
        self.assertEqual(model.payment_state, 'B')
        self.assertEqual(model.order_state, 'B_1')

    def test_nested_model_override_custom_separator_does_not_raise(self):
        # Regression coverage for #716: model_override=True combined with a
        # NestedState separator other than '_' used to raise an AssertionError.
        machine_cls = self._dot_machine_cls()

        class PlainModel(object):
            def __init__(self):
                self.state = None

        model = PlainModel()
        machine = machine_cls(
            model,
            states=['A', {'name': 'B', 'children': ['1', '2'], 'initial': '1'}],
            initial='A', model_override=True)

        # with the override policy, undeclared is_<state> helpers are skipped,
        # but construction succeeds and the generic 'to' navigation still works
        self.assertFalse(hasattr(model, 'is_A'))
        self.assertEqual(model.state, 'A')
        model.to('B.1')
        self.assertEqual(model.state, 'B.1')
        model.to('B.2')
        self.assertEqual(model.state, 'B.2')
        # get_model_state resolves to the innermost NestedState of the dotted path
        self.assertEqual(machine.get_model_state(model).name, '2')
        self.assertTrue(machine.is_state('B.2', model))

    def test_nested_model_override_custom_separator_with_explicit_attribute(self):
        machine_cls = self._dot_machine_cls()

        class WorkflowModel(object):
            def __init__(self):
                self.workflow_state = None

        model = WorkflowModel()
        machine = machine_cls(
            model,
            states=['A', {'name': 'B', 'children': ['1', '2'], 'initial': '1'}],
            initial='A', model_attribute='workflow_state', model_override=True)

        self.assertEqual(model.workflow_state, 'A')
        model.to('B.1')
        self.assertEqual(model.workflow_state, 'B.1')
        # state reading through the machine still resolves the dotted path
        self.assertEqual(machine.get_model_state(model).name, '1')
        self.assertTrue(machine.is_state('B.1', model))

    def test_nested_model_override_replaces_declared_state_check(self):
        class DeclaredCheckModel(object):
            def __init__(self):
                self.state = None

            def is_A(self):
                return 'user defined is_A must be replaced'

        model = DeclaredCheckModel()
        HierarchicalMachine(
            model,
            states=['A', {'name': 'B', 'children': ['1', '2'], 'initial': '1'}],
            initial='A', model_override=True)

        # the declared check is replaced by the machine binding and reflects state A
        self.assertTrue(model.is_A())
        # auto transitions are not declared, so they are skipped by the policy;
        # the generic 'to' navigation added by HierarchicalMachine still works
        model.to('B_1')
        self.assertEqual(model.state, 'B_1')
        self.assertFalse(model.is_A())
