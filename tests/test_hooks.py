"""Tests for hooks, the refund guard, the idempotent refund tool and their loop wiring."""
import pytest
from fakes import response, text_block, tool_use_block

from scoutbot.agent import ALL_TOOLS, run_agent_loop
from scoutbot.hooks import Hooks, audit_hook, refund_guard, run_hooked
from scoutbot.ledger import Ledger
from scoutbot.policy import AUTO_APPROVE_UNDER, BILLING_MANAGER, decide_approval
from scoutbot.tools import ISSUE_REFUND_TOOL, issue_refund, refund_key

CUSTOMERS = {
    "clean": {"found": True, "plan": "pro", "past_refunds_90d": 0},
    "repeat": {"found": True, "plan": "free", "past_refunds_90d": 4},
}


def get_customer(customer_id: str) -> dict:
    """Stub customer lookup over :data:`CUSTOMERS`."""
    return CUSTOMERS.get(customer_id, {"found": False, "customer_id": customer_id})


def approver(answer: bool, calls: list | None = None):
    """Build an approve_fn that always returns ``answer`` and records the reasons it got."""

    def approve(reason: str) -> bool:
        if calls is not None:
            calls.append(reason)
        return answer

    return approve


def refund_args(customer_id: str, amount: float) -> dict:
    return {"customer_id": customer_id, "amount": amount}


@pytest.fixture
def ledger():
    with Ledger.in_memory() as store:
        yield store


# --- run_hooked -------------------------------------------------------------------------


def test_run_hooked_without_hooks_just_executes():
    assert run_hooked("any_tool", {}, lambda: {"ok": True}, None) == {"ok": True}
    assert run_hooked("any_tool", {}, lambda: {"ok": True}, Hooks()) == {"ok": True}


def test_blocking_pre_hook_skips_execute_and_later_pre_hooks():
    executed, later = [], []
    hooks = Hooks(
        pre=[
            lambda name, args: None,
            lambda name, args: {"blocked": True},
            lambda name, args: later.append(name),
        ]
    )

    observation = run_hooked("t", {}, lambda: executed.append(1) or {"ok": True}, hooks)

    assert observation == {"blocked": True}
    assert executed == []
    assert later == []


def test_post_hooks_fire_on_both_outcomes_in_order():
    seen = []
    post = [
        lambda name, args, obs: seen.append(("first", name, obs)),
        lambda name, args, obs: seen.append(("second", name, obs)),
    ]
    blocker = Hooks(pre=[lambda name, args: {"blocked": True}], post=post)
    passer = Hooks(pre=[lambda name, args: None], post=post)

    run_hooked("a", {}, lambda: {"ok": True}, blocker)
    run_hooked("b", {}, lambda: {"ok": True}, passer)

    assert seen == [
        ("first", "a", {"blocked": True}),
        ("second", "a", {"blocked": True}),
        ("first", "b", {"ok": True}),
        ("second", "b", {"ok": True}),
    ]


def test_audit_hook_records_every_call_and_changes_nothing():
    trail = []
    hooks = Hooks(
        pre=[refund_guard(get_customer, approver(False))],
        post=[audit_hook(trail)],
    )

    allowed = run_hooked("look_up_customer", {"customer_id": "clean"}, lambda: {"x": 1}, hooks)
    blocked = run_hooked("issue_refund", refund_args("clean", 900), lambda: {"x": 2}, hooks)

    assert allowed == {"x": 1}
    assert blocked["blocked"] is True
    assert [record["tool"] for record in trail] == ["look_up_customer", "issue_refund"]
    assert trail[1]["observation"] is blocked


# --- refund_guard -----------------------------------------------------------------------


def test_guard_ignores_other_tools_without_reading_their_args():
    def must_not_be_called(_customer_id):
        raise AssertionError("the guard read a customer for a non-refund tool")

    guard = refund_guard(must_not_be_called, approver(False))

    assert guard("research_policy", {"question": "refund window?"}) is None
    assert guard("look_up_customer", {}) is None


def test_guard_blocks_large_refund_without_approval():
    reasons = []
    guard = refund_guard(get_customer, approver(False, reasons))

    observation = guard("issue_refund", refund_args("clean", 900))

    assert observation["blocked"] is True
    assert observation["issued"] is False
    assert BILLING_MANAGER in observation["reason"]
    assert len(reasons) == 1


def test_guard_default_approver_denies():
    assert refund_guard(get_customer)("issue_refund", refund_args("clean", 900))["blocked"]


def test_guard_allows_large_refund_with_approval():
    guard = refund_guard(get_customer, approver(True))

    assert guard("issue_refund", refund_args("clean", 900)) is None


def test_guard_allows_small_refund_without_asking():
    reasons = []
    guard = refund_guard(get_customer, approver(False, reasons))

    assert guard("issue_refund", refund_args("clean", AUTO_APPROVE_UNDER - 1)) is None
    assert reasons == []


def test_guard_sends_repeat_refunder_to_a_human_even_when_small():
    assert refund_guard(get_customer, approver(False))("issue_refund", refund_args("repeat", 5))


def test_guard_blocks_unknown_customer():
    observation = refund_guard(get_customer, approver(True))("issue_refund", refund_args("x", 5))
    assert observation["blocked"] is True
    assert "unknown customer" in observation["reason"]


def test_guard_uses_the_injected_policy():
    def always_needs_human(**_kwargs):
        return decide_approval(amount=10_000, plan="", past_refunds_90d=0, priority="")

    guard = refund_guard(get_customer, approver(False), decide=always_needs_human)

    assert guard("issue_refund", refund_args("clean", 1))["blocked"] is True


# --- issue_refund + ledger --------------------------------------------------------------


def test_refund_key_is_stable():
    assert refund_key("1001", 900) == refund_key("1001", 900.0) == "refund:1001:900.00"


def test_issue_refund_is_idempotent_with_a_ledger(ledger):
    first = issue_refund("1001", 900, ledger=ledger)
    second = issue_refund("1001", 900, ledger=ledger)

    assert first["issued"] is True and first["skipped"] is False
    assert second["issued"] is False and second["skipped"] is True
    assert ledger.entries() == [("refund:1001:900.00", "refunded EUR 900.00 to 1001")]


def test_ledger_survives_reopening(tmp_path):
    path = tmp_path / "ledger.duckdb"
    with Ledger.at(path) as first:
        issue_refund("1001", 900, ledger=first)
    with Ledger.at(path) as second:
        assert issue_refund("1001", 900, ledger=second)["skipped"] is True


def test_guard_and_ledger_answer_different_questions(ledger):
    """Approval lets the refund through once; the ledger, not the guard, stops the repeat."""
    hooks = Hooks(pre=[refund_guard(get_customer, approver(True))])

    def pay():
        return issue_refund("clean", 900, ledger=ledger)

    first = run_hooked("issue_refund", refund_args("clean", 900), pay, hooks)
    again = run_hooked("issue_refund", refund_args("clean", 900), pay, hooks)

    assert first["issued"] is True
    assert again["skipped"] is True
    assert len(ledger.entries()) == 1


# --- loop integration -------------------------------------------------------------------


def ask_for_refund(messages_create, amount: float):
    """Make the fake model call ``issue_refund`` once, then answer."""
    messages_create.side_effect = [
        response(
            text_block("I'll refund the customer."),
            tool_use_block("issue_refund", {"customer_id": "1001", "amount": amount}),
        ),
        response(text_block("Done.")),
    ]


def test_loop_guard_blocks_a_large_refund(messages_create, ledger):
    trail = []
    hooks = Hooks(
        pre=[refund_guard(get_customer=lambda _id: CUSTOMERS["clean"], approve_fn=approver(False))],
        post=[audit_hook(trail)],
    )
    ask_for_refund(messages_create, 900)

    result = run_agent_loop("Refund me 900 EUR", customer_id="1001", hooks=hooks, ledger=ledger)

    assert result.steps[0].action == "issue_refund"
    assert result.steps[0].observation["blocked"] is True
    assert ledger.entries() == []
    assert [record["tool"] for record in trail] == ["issue_refund"]
    tool_names = [tool["name"] for tool in messages_create.call_args_list[0].kwargs["tools"]]
    assert ISSUE_REFUND_TOOL["name"] in tool_names


def test_loop_without_ledger_does_not_offer_or_run_issue_refund(messages_create):
    ask_for_refund(messages_create, 20)

    result = run_agent_loop("Refund me 20 EUR", customer_id="1001")

    assert messages_create.call_args_list[0].kwargs["tools"] == ALL_TOOLS
    assert result.steps[0].observation == {"error": "Unknown tool: issue_refund"}
