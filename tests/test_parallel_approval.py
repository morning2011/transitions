try:
    from builtins import object
except ImportError:
    pass

from unittest import TestCase

from transitions import MachineError
from transitions.extensions.nesting import HierarchicalMachine, NestedState


class NotificationRecorder(object):
    """Records every enter/exit/final notification with the scope it belongs to.

    Notifications are appended as tuples ``(kind, scope)`` so that tests can assert
    both the *order* of notifications and the number of times a certain scope was
    notified. ``kind`` is one of ``'enter'``, ``'exit'`` or ``'final'``.
    """

    def __init__(self):
        self.notifications = []

    def record(self, kind, scope):
        def _callback(*args, **kwargs):
            self.notifications.append((kind, scope))
        return _callback

    def names(self, kind=None, scope=None):
        """Flat list of notification labels, optionally filtered by kind/scope."""
        return ["{0}_{1}".format(k, s) for k, s in self.notifications
                if (kind is None or k == kind) and (scope is None or s == scope)]

    def count(self, kind, scope):
        return len(self.names(kind, scope))


class TestParallelApprovalNotifications(TestCase):
    """Notifications of two parallel approval regions, their parent and the machine.

    The machine models two approval regions (``Region1``/``Region2``) running in
    parallel inside the parent state ``Approval``. Every region may move from
    ``draft`` to a final ``approved`` leaf and may be withdrawn again. The parent
    (and therefore the whole machine) is only considered final when *both* regions
    rest in their final leaf. A ``finish`` transition then leaves the parallel
    scope for a terminal ``Done`` state.
    """

    separator = NestedState.separator

    def _build_machine(self, recorder, region1_final_on_enter=False):
        """Build the two-region parallel approval machine.

        Args:
            recorder: NotificationRecorder receiving all notifications.
            region1_final_on_enter: If True, Region1 itself is tagged ``final`` and
                has no substates, modelling a branch that reaches its terminal state
                the moment the parallel scope is entered.
        """
        rec = recorder.record

        def region(name, index):
            common = {
                'name': name,
                'on_enter': rec('enter', name),
                'on_exit': rec('exit', name),
                'on_final': rec('final', name),
            }
            if index == 1 and region1_final_on_enter:
                # a branch that is final as soon as the parent scope is entered
                common['final'] = True
                return common
            common.update({
                'initial': 'draft',
                'states': [
                    {'name': 'draft',
                     'on_enter': rec('enter', '{0}_draft'.format(name)),
                     'on_exit': rec('exit', '{0}_draft'.format(name))},
                    {'name': 'approved', 'final': True,
                     'on_enter': rec('enter', '{0}_approved'.format(name)),
                     'on_exit': rec('exit', '{0}_approved'.format(name))},
                ],
                'transitions': [
                    ['approve{0}'.format(index), 'draft', 'approved'],
                    ['withdraw{0}'.format(index), 'approved', 'draft'],
                ],
            })
            return common

        states = [
            'Idle',
            {'name': 'Approval',
             'on_enter': rec('enter', 'Approval'),
             'on_exit': rec('exit', 'Approval'),
             'on_final': rec('final', 'Approval'),
             'parallel': [
                 region('Region1', 1),
                 region('Region2', 2),
             ]},
            {'name': 'Done', 'final': True,
             'on_enter': rec('enter', 'Done'),
             'on_exit': rec('exit', 'Done')},
        ]

        def both_regions_approved():
            # the parallel state is represented by a list of active leaf names;
            # Region1 has no leaf states when it is final on entry
            if region1_final_on_enter:
                region1_done = any(
                    s == self._full_name('Approval', 'Region1') for s in machine.state)
                region2_done = any(
                    s.endswith(self._full_name('Region2', 'approved'))
                    for s in machine.state)
                return region1_done and region2_done
            return all(s.endswith('approved') for s in machine.state)

        transitions = [
            ['start', 'Idle', 'Approval'],
            {'trigger': 'finish', 'source': 'Approval', 'dest': 'Done',
             'conditions': both_regions_approved},
            ['reset', 'Done', 'Idle'],
        ]
        machine = HierarchicalMachine(states=states, transitions=transitions,
                                      initial='Idle',
                                      on_final=rec('final', 'MACHINE'))
        return machine

    def _full_name(self, *parts):
        return self.separator.join(parts)

    # ------------------------------------------------------------------
    # scenario 1: ordering of enter/exit/final notifications
    # ------------------------------------------------------------------
    def test_notification_ordering_until_convergence(self):
        recorder = NotificationRecorder()
        machine = self._build_machine(recorder)

        machine.start()
        # entering the parallel scope: parent first, then both regions and finally
        # their initial leaves; no final notification must be fired at this point
        self.assertEqual(
            recorder.names(),
            ['enter_Approval',
             'enter_Region1', 'enter_Region2',
             'enter_Region1_draft', 'enter_Region2_draft'])
        self.assertEqual(0, recorder.count('final', 'MACHINE'))
        recorder.notifications.clear()

        # the first region reaches its final leaf while the other one is still open:
        # only the region's own final notification fires, never the parent's
        machine.approve1()
        self.assertEqual(
            recorder.names(),
            ['exit_Region1_draft', 'enter_Region1_approved', 'final_Region1'])
        self.assertEqual(1, recorder.count('final', 'Region1'))
        self.assertEqual(0, recorder.count('final', 'Approval'))
        self.assertEqual(0, recorder.count('final', 'MACHINE'))
        self.assertFalse(machine.may_finish())
        recorder.notifications.clear()

        # the second region closes and the flow converges: region final first,
        # then exactly one parent final and exactly one machine final
        machine.approve2()
        self.assertEqual(
            recorder.names(),
            ['exit_Region2_draft', 'enter_Region2_approved',
             'final_Region2', 'final_Approval', 'final_MACHINE'])
        self.assertEqual(1, recorder.count('final', 'Region2'))
        self.assertEqual(1, recorder.count('final', 'Approval'))
        self.assertEqual(1, recorder.count('final', 'MACHINE'))
        self.assertTrue(machine.may_finish())

        # leaving the converged parallel scope: both final leaves, both regions and
        # the parent are exited exactly once; entering Done triggers one more
        # machine-level final notification
        recorder.notifications.clear()
        machine.finish()
        self.assertEqual(
            recorder.names(),
            ['exit_Region1_approved', 'exit_Region2_approved',
             'exit_Region1', 'exit_Region2', 'exit_Approval',
             'enter_Done', 'final_MACHINE'])
        for scope in ('Region1_approved', 'Region2_approved',
                      'Region1', 'Region2', 'Approval'):
            self.assertEqual(1, recorder.count('exit', scope),
                             msg="scope {0} exited more than once".format(scope))
        self.assertEqual(1, recorder.count('enter', 'Done'))

    def test_reverse_approval_order_converges_the_same_way(self):
        recorder = NotificationRecorder()
        machine = self._build_machine(recorder)

        machine.start()
        recorder.notifications.clear()

        # approve region 2 first, then region 1: the parent/machine final callbacks
        # must still fire exactly once, right after the second region closes
        machine.approve2()
        self.assertEqual(0, recorder.count('final', 'Approval'))
        machine.approve1()
        self.assertEqual(
            recorder.names()[-3:],
            ['final_Region1', 'final_Approval', 'final_MACHINE'])
        self.assertEqual(1, recorder.count('final', 'Approval'))
        self.assertEqual(1, recorder.count('final', 'MACHINE'))

    # ------------------------------------------------------------------
    # scenario 2: one side finishes, is withdrawn and re-completes
    # ------------------------------------------------------------------
    def test_withdraw_and_recomplete_does_not_replay_old_callbacks(self):
        recorder = NotificationRecorder()
        machine = self._build_machine(recorder)

        machine.start()
        machine.approve1()
        machine.approve2()
        # first convergence: every scope reports completion exactly once
        self.assertEqual(1, recorder.count('final', 'Region1'))
        self.assertEqual(1, recorder.count('final', 'Region2'))
        self.assertEqual(1, recorder.count('final', 'Approval'))
        self.assertEqual(1, recorder.count('final', 'MACHINE'))

        # withdraw region 1: its approved leaf is exited and draft re-entered.
        # neither region final nor parent/machine finals must be replayed here
        before_withdraw = len(recorder.notifications)
        machine.withdraw1()
        self.assertEqual(
            recorder.names()[before_withdraw:],
            ['exit_Region1_approved', 'enter_Region1_draft'])
        self.assertEqual(1, recorder.count('final', 'Approval'))
        self.assertEqual(1, recorder.count('final', 'MACHINE'))
        self.assertFalse(machine.may_finish())

        # re-approve region 1: this is a *new* convergence, so the region, parent
        # and machine each fire one fresh final notification; the callbacks emitted
        # during the first convergence must not show up again
        before_reapprove = len(recorder.notifications)
        machine.approve1()
        self.assertEqual(
            recorder.names()[before_reapprove:],
            ['exit_Region1_draft', 'enter_Region1_approved',
             'final_Region1', 'final_Approval', 'final_MACHINE'])

        # totals over the whole run: Region1 finalized twice (two convergences),
        # Region2 once (never withdrawn) and the parent/machine once per convergence
        self.assertEqual(2, recorder.count('final', 'Region1'))
        self.assertEqual(1, recorder.count('final', 'Region2'))
        self.assertEqual(2, recorder.count('final', 'Approval'))
        self.assertEqual(2, recorder.count('final', 'MACHINE'))
        self.assertTrue(machine.may_finish())

    def test_withdraw_between_convergences_across_full_cycle(self):
        recorder = NotificationRecorder()
        machine = self._build_machine(recorder)

        # first complete cycle with a withdraw/re-approve in the middle
        machine.start()
        machine.approve1()
        machine.approve2()
        machine.withdraw2()
        self.assertFalse(machine.may_finish())
        machine.approve2()
        self.assertTrue(machine.may_finish())
        machine.finish()

        # the two convergences each produce one parent/machine final, and leaving
        # Approval for the final Done adds one machine final on top
        self.assertEqual(2, recorder.count('final', 'Approval'))
        self.assertEqual(2, recorder.count('final', 'Region2'))
        self.assertEqual(3, recorder.count('final', 'MACHINE'))
        # every scope is left exactly once when finishing
        self.assertEqual(1, recorder.count('exit', 'Approval'))
        self.assertEqual(1, recorder.count('exit', 'Region1'))
        self.assertEqual(1, recorder.count('exit', 'Region2'))

        # second, clean cycle: counters keep accumulating but remain exact and no
        # stale callback from the previous cycle is replayed
        machine.reset()
        machine.start()
        recorder.notifications.clear()
        machine.approve1()
        machine.approve2()
        self.assertEqual(
            recorder.names()[-2:], ['final_Approval', 'final_MACHINE'])
        self.assertEqual(1, recorder.count('final', 'Approval'))
        self.assertEqual(1, recorder.count('final', 'MACHINE'))
        machine.finish()
        self.assertEqual(1, recorder.count('exit', 'Approval'))

    def test_withdraw_invalid_outside_approved_leaf(self):
        recorder = NotificationRecorder()
        machine = self._build_machine(recorder)
        machine.start()
        # withdrawing from draft cannot trigger a transition and must not produce
        # any exit/enter/final notification
        recorder.notifications.clear()
        with self.assertRaises(MachineError):
            machine.withdraw1()
        self.assertEqual([], recorder.names())

    # ------------------------------------------------------------------
    # scenario 3: one branch is already final when the scope is entered
    # ------------------------------------------------------------------
    def test_single_branch_final_on_entry(self):
        recorder = NotificationRecorder()
        machine = self._build_machine(recorder, region1_final_on_enter=True)

        machine.start()
        # Region1 is final immediately on entry so its final notification is part
        # of the entry sequence (after Region2's initial leaf has been entered);
        # Region2 still needs an approval, hence neither the parent nor the
        # machine may report completion yet
        self.assertEqual(
            recorder.names(),
            ['enter_Approval', 'enter_Region1', 'enter_Region2',
             'enter_Region2_draft', 'final_Region1'])
        self.assertEqual(0, recorder.count('final', 'Approval'))
        self.assertEqual(0, recorder.count('final', 'MACHINE'))
        self.assertFalse(machine.may_finish())
        recorder.notifications.clear()

        # closing the still-open region converges the flow exactly once
        machine.approve2()
        self.assertEqual(
            recorder.names(),
            ['exit_Region2_draft', 'enter_Region2_approved',
             'final_Region2', 'final_Approval', 'final_MACHINE'])
        self.assertEqual(1, recorder.count('final', 'Approval'))
        self.assertEqual(1, recorder.count('final', 'MACHINE'))
        self.assertTrue(machine.may_finish())

        # withdrawing the only dynamic region must not replay Region1's final
        # notification nor any parent/machine completion
        recorder.notifications.clear()
        machine.withdraw2()
        self.assertEqual(
            recorder.names(),
            ['exit_Region2_approved', 'enter_Region2_draft'])
        self.assertEqual(0, recorder.count('final', 'Region1'))
        self.assertEqual(0, recorder.count('final', 'Approval'))
        self.assertEqual(0, recorder.count('final', 'MACHINE'))

        # re-approving creates a second, distinct convergence
        recorder.notifications.clear()
        machine.approve2()
        self.assertEqual(
            recorder.names(),
            ['exit_Region2_draft', 'enter_Region2_approved',
             'final_Region2', 'final_Approval', 'final_MACHINE'])
        self.assertEqual(1, recorder.count('final', 'Approval'))
        self.assertEqual(1, recorder.count('final', 'MACHINE'))

    def test_early_finished_branch_is_exited_once_when_leaving_scope(self):
        recorder = NotificationRecorder()
        machine = self._build_machine(recorder, region1_final_on_enter=True)

        machine.start()
        machine.approve2()
        self.assertTrue(machine.may_finish())

        recorder.notifications.clear()
        machine.finish()
        # the already-final branch and the dynamically completed branch are both
        # torn down exactly once on the way out of the parallel scope
        self.assertEqual(
            recorder.names(),
            ['exit_Region2_approved', 'exit_Region1',
             'exit_Region2', 'exit_Approval', 'enter_Done', 'final_MACHINE'])
        self.assertEqual(1, recorder.count('exit', 'Region1'))
        self.assertEqual(1, recorder.count('exit', 'Region2'))
        self.assertEqual(1, recorder.count('exit', 'Approval'))
        self.assertEqual(1, recorder.count('enter', 'Done'))
