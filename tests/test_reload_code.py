"""reload_code comes from the shared hot_reload helper; check it is wired in."""

from __future__ import annotations

import sys

from homeassistant.config_entries import ConfigEntryState

from custom_components.lmstudio.const import DOMAIN


async def test_reload_code_leaves_the_entry_loaded(hass, mock_entry, mock_api) -> None:
    mock_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(mock_entry.entry_id)
    await hass.async_block_till_done()
    assert hass.services.has_service(DOMAIN, "reload_code")
    old = sys.modules["custom_components.lmstudio"]

    await hass.services.async_call(DOMAIN, "reload_code", {}, blocking=True)
    await hass.async_block_till_done()

    assert mock_entry.state is ConfigEntryState.LOADED
    assert sys.modules["custom_components.lmstudio"] is not old
    assert hass.services.has_service(DOMAIN, "load_model")
