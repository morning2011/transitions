try:
    from builtins import object
except ImportError:
    pass

import copy
import json
from unittest import TestCase, skipIf

from transitions.extensions.markup import MarkupMachine, HierarchicalMarkupMachine

try:
    from enum import Enum
except ImportError:  # pragma: no cover
    # placeholder for Python < 3.4 without enum
    Enum = None  # type: ignore
    enum = None  # type: ignore
else:
    import enum


# ---------------------------------------------------------------------------
# Domain objects of the approval service.
#
# Callbacks are referenced *by name* in the machine configuration. The markup
# export keeps those names, and a restored machine rebinds them against a newly
# constructed runtime object (or an importable module path). Therefore every
# model used below must live at module level so that ``importlib`` can resolve
# its ``class-name`` when the configuration is reloaded in another process.
# ---------------------------------------------------------------------------


class ApprovalModel(object):
    """A running approval case with stage-specific notifications and gates."""

    def __init__(self):
        self.notifications = []

    # stage-specific business callbacks
    def notify_submission(self):
        self.notifications.append("submission")

    def notify_review_entry(self):
        self.notifications.append("review_entered")

    def notify_approval(self):
        self.notifications.append("approval")

    # condition predicates
    def is_eligible(self):
        return True

    def is_ineligible(self):
        return False

    def gate_blocked(self):
        return True

    def gate_open(self):
        return False


class StatefulApprovalModel(object):
    """Model exercising state-level on_enter/on_exit and transition callbacks."""

    def __init__(self):
        self.log = []

    def enter_review(self):
        self.log.append("enter_review")

    def exit_draft(self):
        self.log.append("exit_draft")

    def prepare_review(self):
        self.log.append("prepare")

    def before_review(self):
        self.log.append("before")

    def after_review(self):
        self.log.append("after")


def _persist(markup):
    """Simulate saving the process definition and loading it in a new process.

    ``MarkupMachine.markup`` is a live dictionary; a persisted definition must
    be an independent snapshot, so round-trip it through JSON the way an
    approval service would store it.
    """
    return json.loads(json.dumps(markup))


def _build_flat_approval_machine(model):
    states = ["draft", "review", "approved", "rejected"]
    transitions = [
        {"trigger": "submit", "source": "draft", "dest": "review",
         "before": "notify_submission", "after": "notify_review_entry",
         "conditions": "is_eligible"},
        {"trigger": "blocked_submit", "source": "draft", "dest": "review",
         "before": "notify_submission", "after": "notify_review_entry",
         "conditions": "is_ineligible"},
        {"trigger": "unless_blocked", "source": "draft", "dest": "review",
         "after": "notify_review_entry", "unless": "gate_blocked"},
        {"trigger": "unless_allowed", "source": "draft", "dest": "review",
         "after": "notify_review_entry", "unless": "gate_open"},
        {"trigger": "approve", "source": "review", "dest": "approved",
         "after": "notify_approval"},
    ]
    return MarkupMachine(model, states=states, transitions=transitions,
                         initial="draft", auto_transitions=False)


class TestApprovalDefinitionExportRestore(TestCase):
    """The approval service saves its process definition and resumes approval
    from the current business state inside a fresh machine/runtime object."""

    def test_markup_is_a_serializable_snapshot_independent_of_the_live_machine(self):
        model = ApprovalModel()
        machine = _build_flat_approval_machine(model)
        model.submit()

        snapshot = _persist(machine.markup)

        # mutating the running machine afterwards must not alter the saved definition
        machine.add_transition("withdraw", "review", "draft")
        self.assertNotIn("withdraw",
                         [t["trigger"] for t in snapshot["transitions"]])
        self.assertTrue(json.dumps(snapshot))  # the definition is JSON-persistable

    def test_restored_machine_resumes_from_current_business_state(self):
        model = ApprovalModel()
        machine = _build_flat_approval_machine(model)
        model.submit()
        self.assertEqual(model.state, "review")

        restored_machine = MarkupMachine(markup=_persist(machine.markup))
        restored = restored_machine.models[0]

        # configuration rebound onto a new runtime object of the same class
        self.assertIsNot(restored, model)
        self.assertIsInstance(restored, ApprovalModel)
        # approval continues exactly where the original process had stopped
        self.assertEqual(restored.state, "review")
        self.assertEqual(sorted(restored_machine.states.keys()),
                         sorted(machine.states.keys()))
        self.assertEqual(sorted(restored_machine.events.keys()),
                         sorted(machine.events.keys()))

        restored.approve()
        self.assertEqual(restored.state, "approved")
        # the notification fired by the resumed transition belongs to the
        # approval stage that was actually reached, not another stage's hook
        self.assertEqual(restored.notifications, ["approval"])

    def test_restored_runtime_object_does_not_inherit_old_callback_history(self):
        model = ApprovalModel()
        machine = _build_flat_approval_machine(model)
        model.submit()
        self.assertEqual(model.notifications, ["submission", "review_entered"])

        restored = MarkupMachine(markup=_persist(machine.markup)).models[0]

        # the new runtime object starts with an empty notification log; the
        # name-based rebinding must not carry the old object's history over
        self.assertEqual(restored.notifications, [])
        restored.approve()
        self.assertEqual(restored.notifications, ["approval"])

    def test_condition_selection_is_unchanged_after_rebinding(self):
        machine = _build_flat_approval_machine(ApprovalModel())
        restored_machine = MarkupMachine(markup=_persist(machine.markup))
        restored = restored_machine.models[0]

        # a transition whose condition evaluates to False is not taken and
        # neither its before nor its after callbacks may run
        self.assertFalse(restored.blocked_submit())
        self.assertEqual(restored.state, "draft")
        self.assertEqual(restored.notifications, [])

        # the same trigger with a passing condition still selects the transition
        self.assertTrue(restored.submit())
        self.assertEqual(restored.state, "review")
        self.assertEqual(restored.notifications, ["submission", "review_entered"])

    def test_unless_clauses_keep_their_selection_semantics(self):
        machine = _build_flat_approval_machine(ApprovalModel())
        restored = MarkupMachine(markup=_persist(machine.markup)).models[0]

        # unless predicate returning True blocks the transition without callbacks
        self.assertFalse(restored.unless_blocked())
        self.assertEqual(restored.state, "draft")
        self.assertEqual(restored.notifications, [])

        # unless predicate returning False lets the transition proceed
        self.assertTrue(restored.unless_allowed())
        self.assertEqual(restored.state, "review")
        self.assertEqual(restored.notifications, ["review_entered"])

    def test_rebound_name_reference_cannot_become_another_stage_notification(self):
        model = ApprovalModel()
        machine = _build_flat_approval_machine(model)
        exported = _persist(machine.markup)

        submit_def = next(t for t in exported["transitions"]
                          if t["trigger"] == "submit")
        approve_def = next(t for t in exported["transitions"]
                           if t["trigger"] == "approve")

        # export stores names, not callable objects; each name stays attached
        # to the exact transition/stage it was configured for
        self.assertEqual(submit_def["before"], ["notify_submission"])
        self.assertEqual(submit_def["after"], ["notify_review_entry"])
        self.assertEqual(submit_def["conditions"], ["is_eligible"])
        self.assertEqual(approve_def["after"], ["notify_approval"])

        restored = MarkupMachine(markup=exported).models[0]
        restored.submit()
        self.assertEqual(restored.notifications, ["submission", "review_entered"])
        restored.approve()
        self.assertEqual(restored.notifications,
                         ["submission", "review_entered", "approval"])

    def test_unresolvable_callback_reference_has_an_explicit_failure(self):
        machine = MarkupMachine(states=["draft", "review"], initial="draft",
                                auto_transitions=False)
        machine.add_transition("submit", "draft", "review",
                               after="no_such_notification")
        exported = _persist(machine.markup)
        self.assertEqual(exported["transitions"][0]["after"],
                         ["no_such_notification"])

        restored_machine = MarkupMachine(markup=exported)
        # construction succeeds (names are resolved lazily at trigger time),
        # but firing the transition must fail loudly instead of silently
        # skipping or invoking an unrelated callable
        with self.assertRaises(AttributeError) as cm:
            restored_machine.submit()
        message = str(cm.exception)
        self.assertIn("no_such_notification", message)
        self.assertIn("could neither be retrieved from the passed model "
                      "nor imported from a module", message)

    def test_unresolvable_condition_reference_blocks_with_a_clear_failure(self):
        machine = MarkupMachine(states=["draft", "review"], initial="draft",
                                auto_transitions=False)
        machine.add_transition("submit", "draft", "review",
                               conditions="no_such_gate",
                               after="notify_approval")
        exported = _persist(machine.markup)

        restored_machine = MarkupMachine(markup=exported)
        # a missing condition predicate is evaluated before any state change,
        # so the failure is explicit and the process stays at its position
        with self.assertRaises(AttributeError) as cm:
            restored_machine.submit()
        self.assertIn("no_such_gate", str(cm.exception))
        self.assertEqual(restored_machine.state, "draft")

    def test_lambda_and_partial_references_are_marked_unrecoverable(self):
        machine = MarkupMachine(states=["A", "B"], initial="A",
                                auto_transitions=False)
        machine.add_transition("lambda_go", "A", "B",
                               conditions=lambda: True)

        def named_predicate(value):
            return value

        from functools import partial
        machine.add_transition("partial_go", "A", "B",
                               conditions=partial(named_predicate, True))

        exported = _persist(machine.markup)
        lambda_def = next(t for t in exported["transitions"]
                          if t["trigger"] == "lambda_go")
        partial_def = next(t for t in exported["transitions"]
                           if t["trigger"] == "partial_go")

        # anonymous callables can only be exported as descriptive strings;
        # those strings must not resolve to a different stage's callback
        self.assertEqual(lambda_def["conditions"], ["<lambda>"])
        self.assertEqual(partial_def["conditions"],
                         ["named_predicate(True)"])

        restored_machine = MarkupMachine(markup=exported)
        with self.assertRaises(AttributeError):
            restored_machine.lambda_go()
        with self.assertRaises(AttributeError):
            restored_machine.partial_go()
        self.assertEqual(restored_machine.state, "A")

    def test_dotted_module_path_callbacks_restore_through_import(self):
        machine = MarkupMachine(states=["A", "B"], initial="A",
                                auto_transitions=False)
        # a dotted name is resolved via module import rather than model lookup
        machine.add_transition("go", "A", "B", after="os.getcwd")

        restored_machine = MarkupMachine(markup=_persist(machine.markup))
        self.assertTrue(restored_machine.go())
        self.assertEqual(restored_machine.state, "B")

    def test_missing_model_class_is_a_clear_construction_failure(self):
        machine = MarkupMachine(ApprovalModel(), states=["draft", "review"],
                                initial="draft", auto_transitions=False)
        exported = _persist(machine.markup)
        self.assertEqual(exported["models"][0]["class-name"],
                         "tests.test_markup_approval.ApprovalModel")

        exported["models"][0]["class-name"] = "tests.nonexistent_module.MissingModel"
        with self.assertRaises((ImportError, AttributeError)):
            MarkupMachine(markup=exported)

    def test_state_and_transition_callbacks_fire_in_order_after_rebinding(self):
        states = [
            {"name": "draft", "on_exit": ["exit_draft"]},
            {"name": "review", "on_enter": ["enter_review"]},
        ]
        machine = MarkupMachine(StatefulApprovalModel(), states=states,
                                initial="draft", auto_transitions=False)
        machine.add_transition("submit", "draft", "review",
                               prepare="prepare_review",
                               before="before_review",
                               after="after_review")

        exported = _persist(machine.markup)
        state_defs = {s["name"]: s for s in exported["states"]}
        self.assertEqual(state_defs["draft"]["on_exit"], ["exit_draft"])
        self.assertEqual(state_defs["review"]["on_enter"], ["enter_review"])

        restored = MarkupMachine(markup=exported).models[0]
        self.assertIsInstance(restored, StatefulApprovalModel)
        restored.submit()
        # prepare -> before -> exit source -> enter destination -> after,
        # i.e. the business callbacks around the migration are unchanged
        self.assertEqual(restored.state, "review")
        self.assertEqual(restored.log,
                         ["prepare", "before", "exit_draft",
                          "enter_review", "after"])


@skipIf(enum is None, "enum is not available")
class TestApprovalEnumExportRestore(TestCase):
    """Enum phases are exported by name; restored processes keep working with
    plain-name states without preserving the original Python enum type."""

    class ApprovalPhase(Enum):
        DRAFT = 1
        REVIEW = 2
        APPROVED = 3
        REJECTED = 4

    def _build(self):
        transitions = [
            {"trigger": "submit", "source": self.ApprovalPhase.DRAFT,
             "dest": self.ApprovalPhase.REVIEW},
            {"trigger": "approve", "source": self.ApprovalPhase.REVIEW,
             "dest": self.ApprovalPhase.APPROVED},
        ]
        return MarkupMachine(states=self.ApprovalPhase, transitions=transitions,
                             initial=self.ApprovalPhase.DRAFT,
                             auto_transitions=False)

    def test_enum_phases_are_exported_as_plain_names(self):
        machine = self._build()
        machine.submit()
        self.assertIsInstance(machine.state, self.ApprovalPhase)

        exported = _persist(machine.markup)
        self.assertEqual(exported["initial"], "DRAFT")
        self.assertEqual([s["name"] for s in exported["states"]],
                         ["DRAFT", "REVIEW", "APPROVED", "REJECTED"])
        transition = exported["transitions"][0]
        self.assertEqual(transition["source"], "DRAFT")
        self.assertEqual(transition["dest"], "REVIEW")
        # the persisted current position is a name, not an enum member
        self.assertEqual(exported["models"][0]["state"], "REVIEW")

    def test_restored_process_continues_without_the_original_enum_type(self):
        machine = self._build()
        machine.submit()

        restored_machine = MarkupMachine(markup=_persist(machine.markup))

        self.assertNotIsInstance(restored_machine.state, Enum)
        self.assertEqual(restored_machine.state, "REVIEW")

        # condition-free continuation still reaches the named target phase
        restored_machine.approve()
        self.assertEqual(restored_machine.state, "APPROVED")

    def test_restored_enum_flow_equals_original_named_flow(self):
        machine = self._build()
        machine.submit()
        restored_machine = MarkupMachine(markup=_persist(machine.markup))

        # both processes accept the same triggers from the same named phase
        self.assertEqual(machine.state.name, restored_machine.state)
        restored_machine.approve()
        machine.approve()
        self.assertEqual(machine.state.name, restored_machine.state)
        self.assertEqual(restored_machine.state, "APPROVED")


class TestHierarchicalApprovalExportRestore(TestCase):
    """Hierarchical approval flows must keep the distinction between a scope's
    local initial state and the model's current business position."""

    def _build_definition(self):
        states = [
            "idle",
            {"name": "review", "initial": "pending",
             "children": [
                 "pending",
                 {"name": "committee", "initial": "z",
                  "children": ["x", "y", "z"]},
             ]},
        ]
        transitions = [
            {"trigger": "start", "source": "idle",
             "dest": "review_pending"},
            {"trigger": "escalate", "source": "review_pending",
             "dest": "review_committee_x"},
            {"trigger": "bump", "source": "review_committee_x",
             "dest": "review_committee_y"},
        ]
        return states, transitions

    def test_local_initial_and_current_position_are_both_preserved(self):
        states, transitions = self._build_definition()
        machine = HierarchicalMarkupMachine(states=states,
                                            transitions=transitions,
                                            initial="idle",
                                            auto_transitions=False)
        machine.start()
        machine.escalate()
        self.assertEqual(machine.state, "review_committee_x")

        exported = _persist(machine.markup)
        restored_machine = HierarchicalMarkupMachine(markup=exported)

        # the nested scope configuration keeps its own local initial states
        self.assertEqual(restored_machine.get_state("review").initial,
                         "pending")
        self.assertEqual(restored_machine.get_state("review_committee").initial,
                         "z")
        # while the business position is restored to the actual parked leaf,
        # which differs from the committee's local initial 'z'
        self.assertEqual(restored_machine.state, "review_committee_x")
        self.assertNotEqual(restored_machine.state, "review_committee_z")

        restored_machine.bump()
        self.assertEqual(restored_machine.state, "review_committee_y")

    def test_same_state_list_does_not_substitute_for_position_restore(self):
        states, transitions = self._build_definition()
        machine = HierarchicalMarkupMachine(states=states,
                                            transitions=transitions,
                                            initial="idle",
                                            auto_transitions=False)
        machine.start()
        machine.escalate()  # parked at review_committee_x

        restored_machine = HierarchicalMarkupMachine(
            markup=_persist(machine.markup))

        # equal state catalogs alone would not prove the process can resume;
        # assert the concrete leaf position and an actual continuation
        self.assertEqual(sorted(restored_machine.states.keys()),
                         sorted(machine.states.keys()))
        self.assertEqual(restored_machine.state, "review_committee_x")
        restored_machine.bump()
        self.assertEqual(restored_machine.state, "review_committee_y")

    def test_local_initial_still_governs_first_entry_after_restore(self):
        states, transitions = self._build_definition()
        # a definition saved before the compound state was ever entered
        fresh_machine = HierarchicalMarkupMachine(states=states,
                                                  transitions=transitions,
                                                  initial="idle",
                                                  auto_transitions=False)
        restored_machine = HierarchicalMarkupMachine(
            markup=_persist(fresh_machine.markup))

        self.assertEqual(restored_machine.state, "idle")
        restored_machine.start()
        # entering 'review' for the first time lands on its local initial,
        # not the leaf another process instance happened to park at
        self.assertEqual(restored_machine.state, "review_pending")

    def test_deeply_nested_initial_survives_a_full_serialization_cycle(self):
        states, transitions = self._build_definition()
        machine = HierarchicalMarkupMachine(states=states,
                                            transitions=transitions,
                                            initial="idle",
                                            auto_transitions=False)
        machine.start()
        machine.escalate()

        # also exercise an in-memory snapshot without a JSON document
        snapshot = copy.deepcopy(machine.markup)
        restored_machine = HierarchicalMarkupMachine(markup=snapshot)

        review_def = next(s for s in restored_machine.markup["states"]
                          if s["name"] == "review")
        self.assertEqual(review_def["initial"], "pending")
        committee_def = next(c for c in review_def["children"]
                             if c["name"] == "committee")
        self.assertEqual(committee_def["initial"], "z")
        self.assertEqual(restored_machine.state, "review_committee_x")

    def test_nested_state_callbacks_rebind_by_name(self):
        states = [
            "idle",
            {"name": "review", "initial": "pending",
             "children": [
                 {"name": "pending", "on_exit": ["exit_draft"]},
                 {"name": "committee", "on_enter": ["enter_review"]},
             ]},
        ]
        transitions = [
            {"trigger": "start", "source": "idle",
             "dest": "review_pending"},
            {"trigger": "escalate", "source": "review_pending",
             "dest": "review_committee"},
        ]
        machine = HierarchicalMarkupMachine(StatefulApprovalModel(),
                                            states=states,
                                            transitions=transitions,
                                            initial="idle",
                                            auto_transitions=False)
        restored = HierarchicalMarkupMachine(
            markup=_persist(machine.markup)).models[0]

        self.assertIsInstance(restored, StatefulApprovalModel)
        restored.start()
        restored.escalate()
        self.assertEqual(restored.state, "review_committee")
        self.assertEqual(restored.log, ["exit_draft", "enter_review"])


class TestMultipleModelsExportRestore(TestCase):
    """Each bound approval case keeps its own position across a save/restore."""

    def test_each_model_resumes_from_its_own_business_state(self):
        first = ApprovalModel()
        second = ApprovalModel()
        transitions = [
            {"trigger": "submit", "source": "draft", "dest": "review",
             "after": "notify_review_entry"},
        ]
        machine = MarkupMachine([first, second], states=["draft", "review"],
                                transitions=transitions, initial="draft",
                                auto_transitions=False)
        first.submit()
        self.assertEqual(first.state, "review")
        self.assertEqual(second.state, "draft")

        restored_machine = MarkupMachine(markup=_persist(machine.markup))
        restored_first, restored_second = restored_machine.models

        self.assertEqual(restored_first.state, "review")
        self.assertEqual(restored_second.state, "draft")
        # the second case can still be advanced from its own restored position
        restored_second.submit()
        self.assertEqual(restored_second.state, "review")
        self.assertEqual(restored_second.notifications, ["review_entered"])
        # and the first case's notification history stays its own
        self.assertEqual(restored_first.notifications, [])
