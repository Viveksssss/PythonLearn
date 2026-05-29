import logging
import os


class Logger(object):
    level_relations = {
        "debug": logging.DEBUG,
        "info": logging.INFO,
        "warning": logging.WARNING,
        "error": logging.ERROR,
        "crit": logging.CRITICAL,
    }

    def __init__(
        self,
        root_path,
        log_name,
        level="info",
        fmt="%(asctime)s - %(levelname)s: %(message)s",
    ):
        """
        初始化日志器

        Args:
            root_path: 日志文件根目录路径
            log_name: 日志文件名
            level: 日志级别，默认 'info'
            fmt: 日志格式，默认包含时间、级别和消息
        """
        self.root_path = root_path
        self.log_name = log_name
        self.fmt = fmt
        self.logger = logging.getLogger(log_name)

        if not self.logger.handlers:
            log_level = log_level = self.level_relations.get(level, logging.INFO)
            # 设置日志的level
            self.logger.setLevel(log_level)
            path = os.path.join(self.root_path, "log")
            os.makedirs(path, exist_ok=True)

            file_name = os.path.join(
                path,
                self.log_name+'.log'
            )

            file_handler = logging.FileHandler(
                file_name,
                encoding="utf-8",
                mode="a",
            )

            formatter = logging.Formatter(self.fmt)
            file_handler.setFormatter(formatter)

            # 设置日志的handlers
            self.logger.addHandler(file_handler)

    def get_logger(self):
        """返回配置好的 logger"""
        return self.logger

    # 便捷方法
    def debug(self, msg):
        self.logger.debug(msg)

    def info(self, msg):
        self.logger.info(msg)

    def warning(self, msg):
        self.logger.warning(msg)

    def error(self, msg):
        self.logger.error(msg)

    def critical(self, msg):
        self.logger.critical(msg)


if __name__ == "__main__":
    log = Logger("../", "test")
