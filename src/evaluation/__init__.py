"""Guarded evaluation pipeline for the final phone-test evaluation (Stage 12).

The package implements the frozen Stage 11 protocol:

- ``protocol``   — frozen model/artifact identities and SHA-256 verification;
- ``guards``     — explicit dataset modes, phone-test access guards, output guards;
- ``model_loader`` — verified E0/E1 checkpoint loading and E2 frozen reference check;
- ``inference``  — manifest loading, deterministic inference and prediction schema;
- ``metrics``    — classification, calibration and selective-prediction metrics;
- ``bootstrap``  — pre-registered bootstrap procedures and decision rules;
- ``run_evaluation`` — command-line entry point (validation dry-run / guarded phone).

The default dataset mode is ``validation_dry_run``.  The phone-test directory is
never referenced unless the caller explicitly requests ``phone_final_evaluation``
with an authorization flag, a user-supplied authorization token in the
environment, and an explicit seed policy.
"""
