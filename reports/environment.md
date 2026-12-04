# Environment record

Generated: 2026-12-03T18:35:05

- Python: 3.8.19
- numpy: 1.24.3
- scipy: 1.10.1
- matplotlib: 3.7.5
- torch: 2.4.0
- Lumerical FDTD: version string is not recorded by the scripts; see reports/fsp_settings.md
- git: not installed on this machine; no commit hash available.
- Code content hash (sha1 over sorted path+sha1 pairs of 66 .py files): `c13c345f0060847dcdf1feab2e2a9a848b432e95`

## Commands
- Unit tests (no solver): `python -m unittest discover -s c:\holo\tests -v`
- Record this file: `python experiments\record_environment.py`
- Figure regeneration: `python figures\make_figures.py`
- Manuscript/SI/cover letter rebuild: `python submission\build_documents.py`

## Per-file sha1

- `VDNN_phase_array.py` 425759d735551c5dd2f9731127dd10085070226c
- `check_env.py` 314c75e72e6242749e2b39ba5afaea3d8c79f952
- `check_log.py` 975cc896bea8d7033f8b6b6b73bf2617fbd75565
- `experiments\extract_refs.py` 3e71f5bfa76d1a22d006ffdf3a68d24c727294de
- `experiments\fdtd_batch.py` e95298d1d3a48e810bad331aa8b942d1f60152bf
- `experiments\fdtd_encode.py` 43a9aeb6a83e05b45e3403b851f008ed92b0d86b
- `experiments\freeze_protocol.py` 7f97af625b5218dbd41e0e1cf636d6dc13b52bd2
- `experiments\make_design_patterns.py` 7c9b1a632c717d7535cbd639baef58948c1d461b
- `experiments\make_manifest.py` 607cce39aa35cd5bcf83cdd4e07621d059249862
- `experiments\phaseA_decode_encoding.py` 47bf922fc3c6b9b32b0ebd7f4c3d0332df8a4afc
- `experiments\phaseA_dup_check.py` f9b04fa8a449b7a5be0623223e720c42bbce42c1
- `experiments\phaseA_extract_docx.py` ee779eb4282c254953f4b72f3c827374ef15d742
- `experiments\phaseA_fdtd_pilot.py` 00509f0f17d8ec5e539c505871fb989301969c46
- `experiments\phaseA_forward_baseline.py` 3b3d6b3d06d30240ecbb12e9fa67b648307a8979
- `experiments\phaseA_match_single.py` 4d71b71281a3c50d636d14c80e9d1dad118d2aa7
- `experiments\phaseA_schema_check.py` dea736b8e5e9873e224f4949328f2f60f24ded48
- `experiments\phaseB_compare_pilot_row0.py` 8a696971a0bf973db161557dd171acb3c122f44b
- `experiments\phaseB_discrepancy.py` 1c80537af2a099fa0ff97dd6a8b202168a80ffe1
- `experiments\phaseB_evaluate.py` 4db92c81ae90de5a2e7db7fccbf2e72a4e9a07d2
- `experiments\phaseB_freeze_pilot.py` ab116b36003c8ccf83d951233e8762203b1e804c
- `experiments\phaseB_inverse_methods.py` 2beaeaa7ac036d04f162d912e4468375c8f6e055
- `experiments\phaseB_pilot_compare.py` ee9d98c763b71260f318b9ae214329c250cbe400
- `experiments\phaseB_reduced_vs_full.py` e3707ab3232d2cbd048abda617c01aa489a274e5
- `experiments\phaseB_shipped_vs_rerun.py` a594f8446edd56656c2847d10ee991084323390e
- `experiments\phaseC_ablation.py` 07c3827100e0ea45603674c294f6cfda19d7ea74
- `experiments\phaseC_ensemble.py` 33bcace361437cd4001d46db60d362ae6a8497aa
- `experiments\phaseE_make_devices.py` 127bacebf8297f7a3fbe26d11cf9287114f9a987
- `experiments\phaseE_supercell.py` 44044e488688bd8cbc362dc63fdf7871a0caf24a
- `experiments\post_batch_s1.py` 074b90875985e0f88f72840a8c6be947bdf281a5
- `experiments\post_chain_phaseE_b3.py` 8d1873c12331fe25a1158aa17ff87e99749b32b5
- `experiments\post_chain_phaseE_rest.py` 3ec9b728416866913bf5d75448555f8bcbebbd9e
- `experiments\record_environment.py` 48dbc16bb2c49536217ae66a7df1958498cebbe8
- `experiments\split_patterns.py` 7f32db3d2bb1d395328c8c8017ec12b6e07cd16d
- `experiments\tmp_append_audit1.py` 66635deadeb2ba87c69e3d28cdcc395e1aecd8f1
- `experiments\tmp_append_audit2.py` 4b303b87d74e94037f2e9154f766303f6e012076
- `experiments\tmp_append_audit3.py` 2ab3f06ae13349147747f3c5ae0ad021fb17a8fc
- `experiments\tmp_append_audit4.py` 7b69ae7ce2753e15e67a2abe011a335c1f860f09
- `experiments\tmp_append_audit5.py` d4942acfff65e4a3c696d5fb5583a290e32a58df
- `experiments\tmp_append_audit6.py` fc4f627642d649e86b5789e73a6e9dccda593cf6
- `experiments\tmp_append_budget1.py` d95aaf624f2ff8640c9ea9a8263f404f4f4dc081
- `experiments\tmp_append_fsp.py` 04b120e16b2c6bc3e1e0f3114d61d63d247bc498
- `experiments\tmp_append_protocol.py` 754082a335c64aade01cff1146d8d9194d19fd30
- `experiments\tmp_backfill_ledger.py` 2fe64bd9e924bdb7441b43c8c2d65367b2fa7b19
- `experiments\tmp_fix_audit.py` 41ea7dd8fd3e05506fee307e0d2e65524a2526b0
- `experiments\tmp_inspect_phaseE.py` 8035deb2a97cb19d9bbb03e6b49c935614753e96
- `experiments\tmp_watch_b1.py` f76338805c72b94cb4614a6fe1ded009ac0be337
- `generate_fdtd_data.py` 4002b0a0b470a7f91bcb892a498941f7e377f6f7
- `generate_report_plots.py` d837676b6a1726f39624cd9b82bbeec6420206e4
- `generate_synthetic.py` 7f9d1cfc8969a9d2ce10fd1372ba82e9cf00592b
- `generate_synthetic_data.py` a25f0b345738cc98d5052f072f380e364a78d099
- `github_push.py` 59bda9a7bef43f5210f1ab3c940644b797afa78e
- `run_forward.py` fa2100da2d2358c9837b688064cdbc71c03b6928
- `run_forward_v2.py` 0d4a7677fcbdb53213fab78e2af16f70f280bea6
- `run_inverse.py` b5f3d8e80361a92e91e983a36e4f4cc4ecd4838b
- `run_inverse_v2.py` 0c9b7735701746bfc00bd40d3149cdfe5c955954
- `run_inverse_v2_orig_fwd.py` f81fdaba5738738bb16f330dfa168d8ba9c68bc4
- `run_inverse_v3.py` 79befccbb47cc7c4b0b0a4c6d2047bf2604b0743
- `setup_git.py` a1d5a2500307b80aaa19901be3aaf0f0e81748e0
- `test_fdtd_vs_dataset.py` 05c3e3953d96ac12b5a9541117d6fab9e9f9646e
- `tests\test_encode_and_cache.py` fc72d03e59b05731f207a3b99a2f791317cbbd73
- `train_back.py` 5f240ccb4edee7fd8e432edff048af7f3622672a
- `train_for.py` b3aa3f92c0daaeff12646f8b4247568c16ed72bf
- `train_forward_mappo.py` 989a0a476ea48c874be9ca711ab77b2c0c1888d9
- `train_inverse_mappo.py` ffa52e08545ed99f799d5184df37d6302b36ed91
- `verify_synthetic_data.py` e2c9011cece00c4d936b5b2e07983b7801364017
- `whole.py` cf71d81602cb9da711acc18d8bfa529473427886
