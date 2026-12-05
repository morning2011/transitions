"""Tests for availability probes (``may_<trigger>``/``may_trigger``) versus committed transitions.

An approval UI usually shows whether an operation is available by running a flow trial first
and only performs the state change when the user actually confirms it.  The public callback
semantics of ``transitions`` differ between both entry points:

* a trial executes the machine's ``prepare_event`` callbacks, the transition's ``prepare``
  callbacks and the guards, so those callbacks may have visible side effects;
* a trial never runs the callbacks that announce a real state change (``before``/``after``,
  state ``exit``/``enter``, ``before_state_change``/``after_state_change``, ``on_final``);
* a trial never runs ``finalize_event``; finalization is the closing semantics of a committed
  event only and is not a state-change notification;
* a committed event runs the complete notification chain and always finalizes;
* an error handled by ``on_exception`` turns the trial into an unavailable result (``False``)
  while leaving the model untouched; an unhandled error propagates but still does not finalize
  a trial.

The same distinctions must hold for a hierarchical machine when a child state inherits an
operation declared on its parent state.
"""

import unittest
from typing import List, Optional

from transitions import Machine
from transitions.extensions import HierarchicalMachine


TRIAL_CALLS = ["prepare_event", "prepare", "guard"]
FLAT_COMMIT_CALLS = [
    "prepare_event", "prepare", "guard", "machine.before_state_change", "transition.before",
    "exit.pending", "enter.approved", "on_final", "transition.after",
    "machine.after_state_change", "finalize",
]
FLAT_COMMIT_NOTIFICATIONS = [
    "machine.before_state_change", "transition.before", "exit.pending", "enter.approved",
    "on_final", "transition.after", "machine.after_state_change",
]
NESTED_TRIAL_CALLS = ["prepare_event", "prepare", "guard"]
NESTED_COMMIT_CALLS = [
    "prepare_event", "prepare", "guard", "machine.before_state_change", "transition.before",
    "exit.review.manager", "exit.review", "enter.approved", "on_final", "transition.after",
    "machine.after_state_change", "finalize",
]
NESTED_COMMIT_NOTIFICATIONS = [
    "machine.before_state_change", "transition.before", "exit.review.manager", "exit.review",
    "enter.approved", "on_final", "transition.after", "machine.after_state_change",
]


class ApprovalRecorder(object):
    """Records callbacks and holds the mutable business conditions of an approval."""

    def __init__(self):
        self.calls: List[str] = []
        self.notifications: List[str] = []
        self.finalizations = 0
        self.prepared = 0
        self.guarded = 0
        self.allowed = True
        self.failure: Optional[Exception] = None
        self.errors: List[Exception] = []

    def notification(self, name):
        def callback(event_data):
            self.calls.append(name)
            self.notifications.append(name)
        return callback

    def finalize_event(self, event_data):
        self.calls.append("finalize")
        self.finalizations += 1

    def prepare_event(self, event_data):
        self.calls.append("prepare_event")
        self.prepared += 1

    def prepare(self, event_data):
        self.calls.append("prepare")
        self.prepared += 1

    def guard(self, event_data):
        self.calls.append("guard")
        self.guarded += 1
        if self.failure is not None:
            raise self.failure
        return self.allowed

    def handle_error(self, event_data):
        self.calls.append("on_exception")
        self.errors.append(event_data.error)


class ApprovalModel(object):
    def __init__(self):
        self.state = None


def build_flat_approval(recorder):
    """A single approval step: pending -> approved (final)."""
    model = ApprovalModel()
    machine = Machine(
        model,
        states=["pending", {"name": "approved", "final": True}],
        initial="pending",
        auto_transitions=False,
        send_event=True,
        prepare_event=recorder.prepare_event,
        finalize_event=recorder.finalize_event,
        on_final=recorder.notification("on_final"),
    )
    machine.add_transition(
        "approve", "pending", "approved",
        conditions=recorder.guard,
        prepare=recorder.prepare,
        before=recorder.notification("transition.before"),
        after=recorder.notification("transition.after"),
    )
    machine.before_state_change.append(recorder.notification("machine.before_state_change"))
    machine.after_state_change.append(recorder.notification("machine.after_state_change"))
    machine.get_state("pending").on_exit.append(recorder.notification("exit.pending"))
    machine.get_state("approved").on_enter.append(recorder.notification("enter.approved"))
    return model, machine


def build_nested_approval(recorder):
    """A composite approval: the child review state inherits the operation of its parent."""
    model = ApprovalModel()
    machine = HierarchicalMachine(
        model,
        states=[
            "draft",
            {"name": "review", "children": ["manager", "compliance"], "initial": "manager"},
            {"name": "approved", "final": True},
        ],
        initial="review_manager",
        auto_transitions=False,
        send_event=True,
        prepare_event=recorder.prepare_event,
        finalize_event=recorder.finalize_event,
        on_final=recorder.notification("on_final"),
    )
    machine.add_transition(
        "approve", "review", "approved",
        conditions=recorder.guard,
        prepare=recorder.prepare,
        before=recorder.notification("transition.before"),
        after=recorder.notification("transition.after"),
    )
    machine.before_state_change.append(recorder.notification("machine.before_state_change"))
    machine.after_state_change.append(recorder.notification("machine.after_state_change"))
    machine.get_state("review_manager").on_exit.append(
        recorder.notification("exit.review.manager"))
    machine.get_state("review").on_exit.append(recorder.notification("exit.review"))
    machine.get_state("approved").on_enter.append(recorder.notification("enter.approved"))
    return model, machine


class TestFlatApprovalTrial(unittest.TestCase):

    def setUp(self):
        self.recorder = ApprovalRecorder()
        self.model, self.machine = build_flat_approval(self.recorder)

    def test_trial_runs_prepare_and_guard_without_announcing_a_change(self):
        self.assertTrue(self.model.may_approve())
        self.assertEqual(self.model.state, "pending")
        self.assertEqual(self.recorder.calls, TRIAL_CALLS)
        # prepare and guard did have their visible side effects ...
        self.assertEqual(self.recorder.prepared, 2)
        self.assertEqual(self.recorder.guarded, 1)
        # ... but no callback announcing the state change was executed ...
        self.assertEqual(self.recorder.notifications, [])
        # ... and in particular finalization did not happen during the trial.
        self.assertNotIn("finalize", self.recorder.calls)
        self.assertNotIn("on_final", self.recorder.calls)

    def test_named_trial_shares_the_trial_semantics(self):
        self.assertTrue(self.model.may_trigger("approve"))
        self.assertEqual(self.model.state, "pending")
        self.assertEqual(self.recorder.calls, TRIAL_CALLS)
        self.assertEqual(self.recorder.notifications, [])

    def test_successful_trial_does_not_commit_or_promise_a_later_commit(self):
        self.assertTrue(self.model.may_approve())
        self.assertEqual(self.model.state, "pending")
        self.assertFalse(self.model.is_approved())

        # Business conditions may change between the trial and the actual submission.
        self.recorder.allowed = False
        self.recorder.calls[:] = []
        self.assertFalse(self.model.approve())

        self.assertEqual(self.model.state, "pending")
        self.assertFalse(self.model.is_approved())
        self.assertEqual(
            self.recorder.calls, ["prepare_event", "prepare", "guard", "finalize"])
        self.assertEqual(self.recorder.prepared, 4)
        self.assertEqual(self.recorder.guarded, 2)
        self.assertEqual(self.recorder.notifications, [])

    def test_commit_announces_the_state_change_and_finalizes(self):
        self.assertTrue(self.model.may_approve())
        self.assertEqual(self.recorder.notifications, [])
        self.recorder.calls[:] = []

        self.assertTrue(self.model.approve())
        self.assertEqual(self.model.state, "approved")
        self.assertTrue(self.model.is_approved())
        self.assertEqual(self.recorder.calls, FLAT_COMMIT_CALLS)
        self.assertEqual(self.recorder.notifications, FLAT_COMMIT_NOTIFICATIONS)
        self.assertEqual(self.recorder.finalizations, 1)

    def test_policy_handled_error_makes_the_trial_unavailable(self):
        self.recorder.failure = RuntimeError("business rule failed")
        self.machine.on_exception.append(self.recorder.handle_error)

        self.assertFalse(self.model.may_approve())
        self.assertEqual(self.model.state, "pending")
        self.assertEqual(
            self.recorder.calls, ["prepare_event", "prepare", "guard", "on_exception"])
        self.assertEqual(self.recorder.notifications, [])
        self.assertNotIn("finalize", self.recorder.calls)
        self.assertEqual(len(self.recorder.errors), 1)
        self.assertIsInstance(self.recorder.errors[0], RuntimeError)

    def test_policy_handled_error_during_commit_leaves_the_model_untouched(self):
        self.recorder.failure = RuntimeError("business rule failed")
        self.machine.on_exception.append(self.recorder.handle_error)

        self.assertFalse(self.model.approve())
        self.assertEqual(self.model.state, "pending")
        self.assertEqual(
            self.recorder.calls,
            ["prepare_event", "prepare", "guard", "on_exception", "finalize"])
        self.assertEqual(self.recorder.notifications, [])
        self.assertEqual(self.recorder.finalizations, 1)
        self.assertEqual(len(self.recorder.errors), 1)
        self.assertIsInstance(self.recorder.errors[0], RuntimeError)

    def test_unhandled_error_propagates_from_the_trial_without_finalizing(self):
        self.recorder.failure = ValueError("business rule failed")

        with self.assertRaises(ValueError):
            self.model.may_approve()

        self.assertEqual(self.model.state, "pending")
        self.assertEqual(self.recorder.calls, TRIAL_CALLS)
        self.assertEqual(self.recorder.notifications, [])
        self.assertNotIn("finalize", self.recorder.calls)

    def test_unhandled_error_during_commit_still_finalizes(self):
        self.recorder.failure = ValueError("business rule failed")

        with self.assertRaises(ValueError):
            self.model.approve()

        self.assertEqual(self.model.state, "pending")
        self.assertEqual(self.recorder.calls, TRIAL_CALLS + ["finalize"])
        self.assertEqual(self.recorder.notifications, [])
        self.assertEqual(self.recorder.finalizations, 1)


class TestNestedApprovalTrial(unittest.TestCase):

    def setUp(self):
        self.recorder = ApprovalRecorder()
        self.model, self.machine = build_nested_approval(self.recorder)

    def test_inherited_trial_runs_prepare_and_guard_without_a_change(self):
        self.assertTrue(self.model.may_approve())
        self.assertTrue(self.model.is_review(allow_substates=True))
        self.assertFalse(self.model.is_approved())
        self.assertEqual(self.recorder.calls, NESTED_TRIAL_CALLS)
        self.assertEqual(self.recorder.notifications, [])
        self.assertNotIn("exit.review.manager", self.recorder.calls)
        self.assertNotIn("exit.review", self.recorder.calls)
        self.assertNotIn("finalize", self.recorder.calls)

    def test_named_trial_shares_the_inherited_trial_semantics(self):
        self.assertTrue(self.model.may_trigger("approve"))
        self.assertEqual(self.model.state, "review_manager")
        self.assertEqual(self.recorder.calls, NESTED_TRIAL_CALLS)
        self.assertEqual(self.recorder.notifications, [])

    def test_inherited_trial_does_not_commit_or_promise_a_later_commit(self):
        self.assertTrue(self.model.may_approve())
        self.assertEqual(self.model.state, "review_manager")

        # The inherited operation is still subject to live business conditions.
        self.recorder.allowed = False
        self.recorder.calls[:] = []
        self.assertFalse(self.model.approve())

        self.assertEqual(self.model.state, "review_manager")
        self.assertFalse(self.model.is_approved())
        self.assertEqual(
            self.recorder.calls, ["prepare_event", "prepare", "guard", "finalize"])
        self.assertEqual(self.recorder.notifications, [])

    def test_commit_of_inherited_operation_notifies_child_and_parent(self):
        self.assertTrue(self.model.may_approve())
        self.recorder.calls[:] = []

        self.assertTrue(self.model.approve())
        self.assertEqual(self.model.state, "approved")
        self.assertTrue(self.model.is_approved())
        self.assertEqual(self.recorder.calls, NESTED_COMMIT_CALLS)
        self.assertEqual(self.recorder.notifications, NESTED_COMMIT_NOTIFICATIONS)
        self.assertIn("exit.review.manager", self.recorder.notifications)
        self.assertIn("exit.review", self.recorder.notifications)
        self.assertEqual(self.recorder.finalizations, 1)

    def test_policy_handled_error_makes_the_inherited_trial_unavailable(self):
        self.recorder.failure = RuntimeError("business rule failed")
        self.machine.on_exception.append(self.recorder.handle_error)

        self.assertFalse(self.model.may_approve())
        self.assertFalse(self.model.may_trigger("approve"))
        self.assertEqual(self.model.state, "review_manager")
        self.assertEqual(self.recorder.notifications, [])
        self.assertNotIn("finalize", self.recorder.calls)
        self.assertIn("on_exception", self.recorder.calls)
        self.assertTrue(self.recorder.errors)
        for error in self.recorder.errors:
            self.assertIsInstance(error, RuntimeError)

    def test_policy_handled_error_during_inherited_commit_keeps_the_model(self):
        self.recorder.failure = RuntimeError("business rule failed")
        self.machine.on_exception.append(self.recorder.handle_error)

        self.assertFalse(self.model.approve())
        self.assertEqual(self.model.state, "review_manager")
        self.assertFalse(self.model.is_approved())
        self.assertEqual(
            self.recorder.calls,
            ["prepare_event", "prepare", "guard", "on_exception", "finalize"])
        self.assertEqual(self.recorder.notifications, [])
        self.assertEqual(self.recorder.finalizations, 1)
        self.assertEqual(len(self.recorder.errors), 1)

    def test_unhandled_error_propagates_from_the_inherited_trial_without_finalizing(self):
        self.recorder.failure = ValueError("business rule failed")

        with self.assertRaises(ValueError):
            self.model.may_approve()

        self.assertEqual(self.model.state, "review_manager")
        self.assertEqual(self.recorder.calls, NESTED_TRIAL_CALLS)
        self.assertEqual(self.recorder.notifications, [])
        self.assertNotIn("finalize", self.recorder.calls)


if __name__ == "__main__":
    unittest.main()
