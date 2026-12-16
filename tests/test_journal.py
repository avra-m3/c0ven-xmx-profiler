"""Run the real ABBA loop against host lists that can exit without flushing."""

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from profiler.timing import _parse

ZE = """
#include <cstdlib>
#include <cstdint>
#include <string>
using ze_driver_handle_t = int;
using ze_device_handle_t = int;
struct ze_driver_properties_t { int stype; unsigned driverVersion = 1; };
struct ze_device_properties_t { int stype; unsigned kernelTimestampValidBits = 64, timerResolution = 1000000000; };
struct ze_kernel_timestamp_result_t { struct { unsigned kernelStart = 0, kernelEnd = 100; } global; };
#define ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES 0
#define ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2 0
#define ZE_CHECK(call) call
void zeDriverGet(uint32_t *n, int *) { *n = 1; }
void zeDeviceGet(int, uint32_t *n, int *) { *n = 1; }
void zeDriverGetProperties(int, ze_driver_properties_t *) {}
void zeDeviceGetProperties(int, ze_device_properties_t *) {}
void zeEventHostReset(int) {}
void zeEventQueryKernelTimestamp(int, ze_kernel_timestamp_result_t *) {}
namespace engine::ze {
struct Card {
  int device = 0;
  unsigned device_id = 1, timer_hz = 1000000000;
  std::string ip() const { return "test"; }
};
struct Runtime { Card card; Card *cards() { return &card; } };
struct EventPool { int operator[](unsigned i) { return i; } };
struct List {
  unsigned stop, calls = 0;
  void execute() { std::this_thread::sleep_for(std::chrono::microseconds(1)); }
  void synchronize() { if (++calls == stop) std::_Exit(42); }
};
}
"""

DRIVER = """
#include <thread>
#include "dispatch.h"
int main(int, char **argv) {
  engine::ze::Runtime rt;
  engine::ze::List a{0}, b{unsigned(std::stoul(argv[1]))};
  engine::ze::EventPool events;
  profile::device(rt);
  profile::journal(0, "upload");
  if (b.stop == 99) std::_Exit(42);
  profile::journal(0, "uploaded");
  profile::measure(rt, a, b, events, 0, 3);
}
"""


class DispatchJournal(unittest.TestCase):
    def test_last_stage_survives_abrupt_exit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ze").mkdir()
            (root / "ze/ze.h").write_text(ZE)
            (root / "driver.cpp").write_text(DRIVER)
            exe = root / "driver"
            include = Path(__file__).resolve().parents[1] / "profiler"
            subprocess.run(["c++", "-std=c++20", "-I", root, "-I", include, root / "driver.cpp", "-o", exe], check=True)

            def run(stop, expected):
                result = subprocess.run([exe, str(stop)], capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, expected, result.stderr)
                return result.stdout

            self.assertTrue(run(99, 42).endswith("case=0 stage=upload\n"))
            self.assertTrue(run(1, 42).endswith("stage=wait phase=warmup round=0 step=1 arm=1 slot=0\n"))
            interrupted = run(6, 42)
            self.assertTrue(interrupted.endswith("stage=wait phase=sample round=0 step=2 arm=1 slot=0\n"))
            self.assertEqual(interrupted.count("SAMPLE "), 2)
            proof = {"ip": "test", "device_id": 1}
            with self.assertRaisesRegex(ValueError, "incomplete"):
                _parse(interrupted, proof, 1, 3)
            _, samples = _parse(run(0, 0), proof, 1, 3)
            self.assertEqual([s["arm"] for s in samples], [0, 1, 1, 0] * 3)
