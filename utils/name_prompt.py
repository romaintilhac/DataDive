"""Small modal prompts for naming saved datasets and projects."""

import streamlit as st


_ACTIVE_PROMPT_KEY = "_datadive_active_name_prompt"
_FEEDBACK_KEY = "_datadive_name_prompt_feedback"


@st.dialog("Name this item", width="small")
def _render_dialog(prompt_id, title, label, default_name, on_submit):
    st.markdown(f"**{title}**")
    name = st.text_input(label, key=f"_datadive_name_prompt_value_{prompt_id}")
    save_col, cancel_col = st.columns(2)
    with save_col:
        if st.button("Save", type="primary", key=f"_datadive_name_prompt_save_{prompt_id}", width="stretch"):
            if not name.strip():
                st.error("Enter a name to save this item.")
            else:
                try:
                    message = on_submit(name.strip())
                    if message is not None:
                        st.session_state[_FEEDBACK_KEY] = (prompt_id, message)
                    st.session_state.pop(_ACTIVE_PROMPT_KEY, None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save: {exc}")
    with cancel_col:
        if st.button("Cancel", key=f"_datadive_name_prompt_cancel_{prompt_id}", width="stretch"):
            st.session_state.pop(_ACTIVE_PROMPT_KEY, None)
            st.rerun()


def request_name_prompt(prompt_id: str, default_name: str) -> None:
    """Open the shared save-name dialog on the next Streamlit run."""
    st.session_state[_ACTIVE_PROMPT_KEY] = prompt_id
    st.session_state[f"_datadive_name_prompt_value_{prompt_id}"] = str(default_name or "")
    st.rerun()


def render_name_prompt(
    prompt_id: str,
    *,
    title: str,
    label: str,
    default_name: str,
    on_submit,
) -> str | None:
    """Render this workflow's active prompt and return its completion notice."""
    feedback = st.session_state.get(_FEEDBACK_KEY)
    if feedback and feedback[0] == prompt_id:
        st.session_state.pop(_FEEDBACK_KEY, None)
        return feedback[1]

    if st.session_state.get(_ACTIVE_PROMPT_KEY) == prompt_id:
        _render_dialog(prompt_id, title, label, default_name, on_submit)
    return None
