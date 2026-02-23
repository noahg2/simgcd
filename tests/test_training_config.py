import unittest

from simgcd.training_config import (
    SimGcdDataConfig,
    SimGcdExperimentConfig,
    SimGcdLossConfig,
    SimGcdModelConfig,
    SimGcdOptimizerConfig,
    SimGcdRuntimeConfig,
    SimGcdScheduleConfig,
    SimGcdPretrainDataConfig,
    SimGcdPretrainExperimentConfig,
    SimGcdPretrainLossConfig,
    SimGcdPretrainModelConfig,
    SimGcdPretrainOptimizerConfig,
    SimGcdPretrainRuntimeConfig,
)


class TrainingConfigTests(unittest.TestCase):
    def test_experiment_config_construction(self):
        config = SimGcdExperimentConfig(
            data=SimGcdDataConfig(
                root="./data",
                known_classes=[0, 1, 2, 3, 4],
                labeled_fraction=0.5,
                seed=7,
                train=True,
                download=False,
                batch_size=128,
                num_workers=4,
                pin_memory=True,
            ),
            model=SimGcdModelConfig(hidden_dim=128, projection_dim=64, num_prototypes=10),
            loss=SimGcdLossConfig(
                lambda_balance=0.35,
                temperature_u=0.07,
                temperature_c=1.0,
                temperature_s=0.1,
                temperature_t=0.07,
                entropy_weight=0.1,
            ),
            optimizer=SimGcdOptimizerConfig(
                optimizer_name="sgd",
                learning_rate=0.1,
                weight_decay=1e-4,
                momentum=0.9,
            ),
            schedule=SimGcdScheduleConfig(
                teacher_temperature_mode="linear_warmup",
                teacher_temperature_start=0.07,
                teacher_temperature_end=0.04,
                teacher_temperature_warmup_epochs=30,
                lr_schedule_mode="constant",
            ),
            runtime=SimGcdRuntimeConfig(seed=7, num_epochs=200, device="cpu"),
        )
        self.assertEqual(config.data.batch_size, 128)
        self.assertEqual(config.model.num_prototypes, 10)
        self.assertEqual(config.runtime.num_epochs, 200)

    def test_invalid_loss_config_raises(self):
        with self.assertRaises(ValueError):
            _ = SimGcdLossConfig(
                lambda_balance=1.1,
                temperature_u=0.07,
                temperature_c=1.0,
                temperature_s=0.1,
                temperature_t=0.07,
                entropy_weight=0.1,
            )
        with self.assertRaises(ValueError):
            _ = SimGcdLossConfig(
                lambda_balance=0.35,
                temperature_u=0.07,
                temperature_c=1.0,
                temperature_s=0.1,
                temperature_t=0.07,
                entropy_weight=-0.01,
            )

    def test_invalid_schedule_config_raises(self):
        with self.assertRaises(ValueError):
            _ = SimGcdScheduleConfig(
                teacher_temperature_mode="quadratic_warmup",
                teacher_temperature_start=0.07,
                teacher_temperature_end=0.04,
                teacher_temperature_warmup_epochs=30,
                lr_schedule_mode="constant",
            )
        with self.assertRaises(ValueError):
            _ = SimGcdScheduleConfig(
                teacher_temperature_mode="linear_warmup",
                teacher_temperature_start=0.07,
                teacher_temperature_end=0.04,
                teacher_temperature_warmup_epochs=0,
                lr_schedule_mode="constant",
            )
        with self.assertRaises(ValueError):
            _ = SimGcdScheduleConfig(
                teacher_temperature_mode="linear_warmup",
                teacher_temperature_start=0.07,
                teacher_temperature_end=0.04,
                teacher_temperature_warmup_epochs=30,
                lr_schedule_mode="cosine",
            )

    def test_pretrain_experiment_config_construction(self):
        config = SimGcdPretrainExperimentConfig(
            data=SimGcdPretrainDataConfig(
                root="./data",
                known_classes=[0, 1, 2, 3, 4],
                labeled_fraction=0.5,
                seed=7,
                train=True,
                download=False,
                batch_size=128,
                num_workers=4,
                pin_memory=True,
                shuffle=True,
            ),
            model=SimGcdPretrainModelConfig(
                hidden_dim=128,
                projection_dim=64,
                num_prototypes=10,
            ),
            loss=SimGcdPretrainLossConfig(temperature_u=0.07),
            optimizer=SimGcdPretrainOptimizerConfig(
                optimizer_name="adamw",
                learning_rate=1e-3,
                weight_decay=1e-4,
                momentum=0.0,
            ),
            runtime=SimGcdPretrainRuntimeConfig(seed=7, num_epochs=50, device="cpu"),
        )
        self.assertEqual(config.data.batch_size, 128)
        self.assertEqual(config.model.num_prototypes, 10)
        self.assertEqual(config.loss.temperature_u, 0.07)
        self.assertEqual(config.runtime.num_epochs, 50)

    def test_invalid_pretrain_loss_config_raises(self):
        with self.assertRaises(ValueError):
            _ = SimGcdPretrainLossConfig(temperature_u=0.0)


if __name__ == "__main__":
    unittest.main()
