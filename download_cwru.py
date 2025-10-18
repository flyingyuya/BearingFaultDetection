#!/usr/bin/env python3
import ssl
from cwru.cwru import CWRU


if __name__ == '__main__':
    # CWRU("12DriveEndFault", "1797", 384)
    
    # 存储原始的默认 HTTPS 上下文创建函数
    _create_default_https_context_original = None

    # 检查 ssl 模块是否有 _create_default_https_context 属性
    # （在某些旧版本或特殊配置中可能没有，但通常会有）
    if hasattr(ssl, '_create_default_https_context'):
        _create_default_https_context_original = ssl._create_default_https_context
        # 将默认的 HTTPS 上下文设置为一个不验证证书的上下文
        ssl._create_default_https_context = ssl._create_unverified_context
    else:
        print("警告: 无法找到 ssl._create_default_https_context。可能无法禁用SSL验证。")

    try:
        # 您的原始代码，现在会使用修改后的全局 SSL 上下文进行下载
        for rpm in ["1797", 
                    # "1772", 
                    # "1750", 
                    # "1730"
        ]:
            CWRU("12DriveEndFault", rpm, 384, 'Datasets')
        
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        # 无论是否发生错误，都尝试恢复原始的 SSL 上下文
        if _create_default_https_context_original:
            ssl._create_default_https_context = _create_default_https_context_original