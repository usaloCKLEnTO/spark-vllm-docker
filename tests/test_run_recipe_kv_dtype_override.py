#!/usr/bin/env python3
"""KV-cache dtype must be a typed override, not a hardcoded recipe literal.

The 0731 recipe hardcoded `--kv-cache-dtype fp8`, so the only way to try the
experimental `nvfp4_ds_mla` path was the extra-args channel — which appends,
leaving the flag twice, and (because the key had no override to collide with)
without tripping the duplicate warning. That is the same defect the scheduler
knobs had; this closes it for the dtype.

The value under test is not assumed: `nvfp4_ds_mla` was read out of the live
image's `vllm.config.cache.CacheDType` literal.

Run: python3 -m unittest tests.test_run_recipe_kv_dtype_override -v
"""

from __future__ import annotations

import unittest

from tests.test_run_recipe_scheduler_overrides import count_flag, flag_value, rendered_command, run_dry

RECIPE_DEFAULT_KV_DTYPE = 'fp8'
NVFP4 = 'nvfp4_ds_mla'


class KvDtypeIsATypedOverride(unittest.TestCase):
    def test_default_is_the_recipe_value(self):
        command = rendered_command(run_dry())
        self.assertEqual(flag_value(command, '--kv-cache-dtype'), RECIPE_DEFAULT_KV_DTYPE)
        self.assertEqual(count_flag(command, '--kv-cache-dtype'), 1, command)

    def test_override_is_accepted_and_renders_once(self):
        result = run_dry('--kv-cache-dtype', NVFP4)
        self.assertEqual(result.returncode, 0, result.stderr)
        command = rendered_command(result)
        self.assertEqual(flag_value(command, '--kv-cache-dtype'), NVFP4)
        self.assertEqual(count_flag(command, '--kv-cache-dtype'), 1, command)
        self.assertNotIn(RECIPE_DEFAULT_KV_DTYPE, command.split('--kv-cache-dtype')[1][:40])

    def test_duplicate_in_extra_args_warns(self):
        result = run_dry('--kv-cache-dtype', NVFP4, '--', '--kv-cache-dtype', 'fp8')
        self.assertIn('duplicates --kv-cache-dtype override', result.stdout)

    def test_override_composes_with_the_scheduler_overrides(self):
        command = rendered_command(
            run_dry('--kv-cache-dtype', NVFP4, '--max-num-batched-tokens', '4096',
                    '--gpu-memory-utilization', '0.90', '--max-model-len', '500000')
        )
        for flag in ('--kv-cache-dtype', '--max-num-batched-tokens',
                     '--gpu-memory-utilization', '--max-model-len'):
            self.assertEqual(count_flag(command, flag), 1, f'{flag} in:\n{command}')


if __name__ == '__main__':
    unittest.main()
