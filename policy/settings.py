"""Settings used by the validated ZU release."""

_SETTINGS = {
    "RC_DITTO_CONFIRM_MATCHING_NUT": "1",
    "RC_DITTO_FAR_SIDE_PLAN": "1",
    "RC_DITTO_LATE_RECOVERY": "1",
    "RC_DITTO_M12_CARRY": "slow",
    "RC_DITTO_M12_COMPOUND_269": "retry",
    "RC_DITTO_M12_PAD_SWEEP": "1",
    "RC_DITTO_M12_WIDE": "forward",
    "RC_DITTO_M16_POST_LEARNED": "1",
    "RC_DITTO_M16_TRAY_LEARNED": "1",
    "RC_DITTO_M20_BORE_LEARNED": "1",
    "RC_DITTO_M20_BORE_VERIFIED": "1",
    "RC_DITTO_M20_NUT_AXIS": "1",
    "RC_DITTO_M20_POST_LEARNED": "1",
    "RC_DITTO_M20_TRAY_RECOVERY": "1",
    "RC_DITTO_ORDER_BINDING": "1",
    "RC_DITTO_ORDER_M24_RAISED": "1",
    "RC_DITTO_ORDER_M24_RAISED_VETO": "1",
    "RC_DITTO_ORDER_TRAY_SCAN": "1",
    "RC_DITTO_ORDER_TRAY_SETTLE": "1",
    "RC_DITTO_POCKET_YAW": "1",
    "RC_DITTO_RING_CENTER": "1",
    "RC_DITTO_SEMANTIC_CANONICAL": "1",
    "RC_DITTO_SEMANTIC_POSTS": "1",
    "RC_DITTO_SEMANTIC_POST_SEARCH": "1",
    "RC_DITTO_SINGLE_NUT_POCKET_FLOW": "1",
    "RC_DITTO_SINGLE_NUT_TRAY_FLOW": "1",
    "RC_DITTO_SINGLE_TRAY_FLOW": "1",
    "RC_DITTO_STACK_VERIFY": "1",
    "RC_DITTO_TIP_RGB": "1",
    "RC_DITTO_TRAY_FORCE_HEADING": "1",
}


def release_option(name, default=None):
    """Return the release setting or the caller default."""
    return _SETTINGS.get(name, default)
