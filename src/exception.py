import sys

from src.logger import logging


def error_message_detail(error: Exception, error_detail: sys) -> str:
    """Format an error message with the script name, line number, and details."""
    _, _, exc_tb = error_detail.exc_info()
    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno
    return (
        f"Error occurred in python script name [{file_name}] "
        f"line number [{line_number}] error message [{error}]"
    )


class CustomException(Exception):
    """Custom exception that captures file name, line number, and error message."""

    def __init__(self, error_message: Exception, error_detail: sys) -> None:
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail=error_detail)
        logging.error(self.error_message)

    def __str__(self) -> str:
        return self.error_message
