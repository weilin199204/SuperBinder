import os
import importlib


# 用于存储所有导出的函数名
__all__ = []

# 获取当前包目录路径
pkg_dir = os.path.dirname(__file__)


# 遍历所有.py文件（排除__init__.py）
for filename in os.listdir(pkg_dir):
    if filename.endswith(".py") and filename != "__init__.py":
        # 提取模块名（去掉.py）
        module_name = filename[:-3]
        # 动态导入模块
        module = importlib.import_module(f".{module_name}", package=__name__)
        # 获取模块中的__all__列表（如果存在）
        if hasattr(module, "__all__"):
            functions = module.__all__
        else:
            # 如果模块没有定义__all__，则导入所有不以_开头的函数
            functions = [name for name in dir(module) if not name.startswith("_")]
        # 将函数添加到当前包的命名空间
        for func_name in functions:
            globals()[func_name] = getattr(module, func_name)

        __all__.extend(functions)