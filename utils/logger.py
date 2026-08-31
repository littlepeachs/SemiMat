import logging


class TrainLogger:
    def __init__(self):
        self.val_res = []

    def add_result(self, runner_out):
        self.val_res.append(runner_out)
        logging.info(f"Best validation MAE: {runner_out}")

    def print_statistics(self):
        logging.info(f"Validation-selected MAEs: {self.val_res}")
