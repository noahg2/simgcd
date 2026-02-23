import unittest

from simgcd.schedules import resolve_learning_rate, resolve_teacher_temperature
from simgcd.training_config import SimGcdScheduleConfig


class ScheduleResolverTests(unittest.TestCase):
    def _make_schedule_config(self, warmup_epochs: int) -> SimGcdScheduleConfig:
        return SimGcdScheduleConfig(
            teacher_temperature_mode="linear_warmup",
            teacher_temperature_start=0.07,
            teacher_temperature_end=0.04,
            teacher_temperature_warmup_epochs=warmup_epochs,
            lr_schedule_mode="constant",
        )

    def test_teacher_temperature_linear_warmup_reaches_end_and_stays(self):
        config = self._make_schedule_config(warmup_epochs=4)
        values = [
            resolve_teacher_temperature(
                epoch_index=epoch,
                num_epochs=8,
                schedule_config=config,
            )
            for epoch in range(8)
        ]
        self.assertAlmostEqual(values[0], 0.07, places=7)
        self.assertAlmostEqual(values[1], 0.06, places=7)
        self.assertAlmostEqual(values[2], 0.05, places=7)
        self.assertAlmostEqual(values[3], 0.04, places=7)
        self.assertAlmostEqual(values[4], 0.04, places=7)
        self.assertAlmostEqual(values[7], 0.04, places=7)

    def test_teacher_temperature_single_warmup_epoch_returns_end(self):
        config = self._make_schedule_config(warmup_epochs=1)
        value = resolve_teacher_temperature(
            epoch_index=0,
            num_epochs=3,
            schedule_config=config,
        )
        self.assertAlmostEqual(value, 0.04, places=7)

    def test_teacher_temperature_cosine_mode_is_still_supported(self):
        config = SimGcdScheduleConfig(
            teacher_temperature_mode="cosine_warmup",
            teacher_temperature_start=0.07,
            teacher_temperature_end=0.04,
            teacher_temperature_warmup_epochs=4,
            lr_schedule_mode="constant",
        )
        values = [
            resolve_teacher_temperature(
                epoch_index=epoch,
                num_epochs=8,
                schedule_config=config,
            )
            for epoch in range(8)
        ]
        self.assertAlmostEqual(values[0], 0.07, places=7)
        self.assertAlmostEqual(values[3], 0.04, places=7)
        self.assertAlmostEqual(values[7], 0.04, places=7)

    def test_learning_rate_constant_mode(self):
        config = self._make_schedule_config(warmup_epochs=3)
        for epoch in range(5):
            lr = resolve_learning_rate(
                epoch_index=epoch,
                num_epochs=5,
                schedule_config=config,
                base_learning_rate=0.1,
            )
            self.assertAlmostEqual(lr, 0.1, places=8)


if __name__ == "__main__":
    unittest.main()
