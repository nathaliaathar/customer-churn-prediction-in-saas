# Title: Test Streamlit session-state persistence, Details navigation, and methodology transparency
# Explanation: Verify chat history, filters, customer selection, and simulator state survive navigation.

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_session_persistence_across_details_click_and_page_switches():
    # Title: Verify clicking customer Details preserves chat history, filters, and simulator state
    # Explanation: Ensure in-session button callbacks replace page-reloading anchor links cleanly.
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    assert not at.exception

    # 1. Select a segment filter on Overview
    at.selectbox(key="w_ov_tier").set_value("Enterprise").run()
    assert not at.exception
    assert at.session_state["ov_tier_state"] == "Enterprise"

    # 2. Configure simulator budget and enable Advanced Scenario Mode
    at.radio(key="w_nav").set_value("strategy").run()
    assert not at.exception
    at.number_input(key="w_budget").set_value(15000.0).run()
    at.checkbox(key="w_adv_mode").set_value(True).run()
    assert not at.exception
    assert at.session_state["budget"] == 15000.0
    assert at.session_state["advanced_mode"] is True

    # 3. Ask a question in AI Copilot and confirm chat_history is populated
    at.radio(key="w_nav").set_value("copilot").run()
    assert not at.exception
    at.button(key="suggest_btn_0").click().run()
    assert not at.exception
    assert len(at.session_state["chat_history"]) == 1

    # 4. Return to Overview: confirm Enterprise filter is preserved, then click Details -> on CUST-043640
    at.radio(key="w_nav").set_value("overview").run()
    assert not at.exception
    assert at.session_state["ov_tier_state"] == "Enterprise"
    at.button(key="btn_detail_ov_CUST-043640").click().run()
    assert not at.exception

    # 5. Verify navigation landed on Customer Explorer with CUST-043640 AND preserved chat + simulator state
    assert at.session_state["nav"] == "customers"
    assert at.session_state["selected_customer"] == "CUST-043640"
    assert len(at.session_state["chat_history"]) == 1
    assert at.session_state["budget"] == 15000.0
    assert at.session_state["advanced_mode"] is True
    assert at.session_state["ov_tier_state"] == "Enterprise"


def test_model_methodology_disclosure_and_no_frontend_api_key_input():
    # Title: Verify Model & Methodology transparency metrics and server-only credential handling
    # Explanation: Confirm validated AP, baseline, calibration, horizon notes, and zero browser key inputs.
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    assert not at.exception

    expander_labels = [exp.label for exp in at.expander]
    assert any("Model & Methodology" in lbl for lbl in expander_labels)

    full_html = " ".join(m.value for m in at.markdown)
    assert "0.1049" in full_html
    assert "0.0320" in full_html
    assert "Sigmoid" in full_html
    assert "cross-sectional" in full_html

    # Switch to AI Copilot and confirm no password/API-key textbox is exposed in frontend
    at.radio(key="w_nav").set_value("copilot").run()
    assert not at.exception
    input_labels = [ti.label for ti in at.text_input]
    assert all("api key" not in lbl.lower() for lbl in input_labels)
