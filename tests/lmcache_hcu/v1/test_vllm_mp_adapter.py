# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse upstream LMCache functional tests."""

from lmcache_tests.v1.test_vllm_mp_adapter import (
    fake_adapter,
    test_dropped_retrieve_reported_once_via_healthy_get_finished,
    test_dropped_retrieve_reported_once_via_unhealthy_get_finished,
    test_heartbeat_first_ping_runs_callback_before_setting_event,
    test_heartbeat_lazy_start_wires_callback_before_start,
    test_instance_id_is_uuid_derived_63_bit_int,
    test_instance_id_logged_at_info_on_construction,
    test_load_store_op_accepts_per_group_block_ids,
    test_recover_callback_rebuilds_transfer_ctx_without_closing_previous,
    test_recover_callback_skips_register_after_stop_requested,
    test_register_kv_caches_cpu_submits_engine_driven_context_registration,
    test_register_kv_caches_raises_connection_error_on_timeout,
    test_register_kv_caches_updates_kv_caches_and_submits,
    test_register_uses_local_context_when_self_transfer_ctx_nulled,
    test_retrieve_keeps_event_until_future_finishes,
    test_shutdown_stops_heartbeat_before_unregister,
    test_shutdown_without_heartbeat_sends_unregister,
    test_startup_does_not_warn_for_default_heartbeat_interval,
    test_startup_warns_when_heartbeat_interval_exceeds_reap_floor,
    test_store_keeps_event_until_future_finishes,
    test_straggler_cycle_after_stop_skips_callback_and_event,
    test_submit_retrieve_request_tracks_returned_future,
    test_submit_store_request_expands_block_ids_to_views,
    test_submit_store_request_tracks_returned_future,
)
