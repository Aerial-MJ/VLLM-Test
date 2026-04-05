"""
FastAPI服务器
"""
import asyncio
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from .routes import router
from ..utils.logger import setup_logger
from ..models.vllm_engine import VLLMEngine

logger = setup_logger(__name__)


class APIServer:
    """API服务器类"""
    
    def __init__(self, engine: VLLMEngine, config):
        """初始化API服务器
        
        Args:
            engine: VLLM引擎
            config: 配置对象
        """
        self.engine = engine
        self.config = config
        self.app = self._create_app()
        self._setup_routes()
        self._setup_middleware()
    
    def _create_app(self) -> FastAPI:
        """创建FastAPI应用
        
        Returns:
            FastAPI应用实例
        """
        app = FastAPI(
            title="VLLM Qwen推理服务",
            description="基于VLLM的本地Qwen大模型推理API服务",
            version="1.0.0",
            docs_url="/docs",
            redoc_url="/redoc",
            openapi_url="/openapi.json",
        )
        
        return app
    
    def _setup_routes(self):
        """设置路由"""
        self.app.include_router(router, prefix=self.config.server.api_prefix)
        
        # 添加健康检查端点
        @self.app.get("/health")
        async def health_check():
            """健康检查"""
            return {
                "status": "healthy",
                "service": "vllm-qwen-inference",
                "model_loaded": self.engine.llm is not None
            }
        
        # 添加根端点
        @self.app.get("/")
        async def root():
            """根端点"""
            return {
                "service": "VLLM Qwen推理服务",
                "version": "1.0.0",
                "docs": "/docs",
                "health": "/health"
            }
    
    def _setup_middleware(self):
        """设置中间件"""
        # CORS中间件
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=self.config.server.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # GZIP压缩中间件
        self.app.add_middleware(GZipMiddleware, minimum_size=1000)
        
        # 自定义中间件：请求日志
        @self.app.middleware("http")
        async def log_requests(request, call_next):
            """记录请求日志"""
            logger.info(f"收到请求: {request.method} {request.url.path}")
            response = await call_next(request)
            logger.info(f"响应状态: {response.status_code}")
            return response
        
        # 自定义中间件：异常处理
        @self.app.middleware("http")
        async def handle_exceptions(request, call_next):
            """处理异常"""
            try:
                return await call_next(request)
            except Exception as e:
                logger.error(f"请求处理异常: {e}", exc_info=True)
                return JSONResponse(
                    status_code=500,
                    content={
                        "error": "内部服务器错误",
                        "message": str(e),
                        "type": type(e).__name__
                    }
                )
    
    def run(self, host: str = "0.0.0.0", port: int = 8000):
        """运行服务器
        
        Args:
            host: 主机地址
            port: 端口
        """
        logger.info(f"启动服务器: {host}:{port}")
        logger.info(f"API文档: http://{host}:{port}/docs")
        logger.info(f"健康检查: http://{host}:{port}/health")
        
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            log_level=self.config.server.log_level,
            workers=self.config.server.workers,
            reload=self.config.server.reload,
            timeout_keep_alive=self.config.server.request_timeout,
        )
    
    def get_openapi_schema(self) -> dict:
        """获取OpenAPI模式
        
        Returns:
            OpenAPI模式字典
        """
        return self.app.openapi()
    
    def mount_engine(self):
        """挂载引擎到应用状态"""
        @self.app.on_event("startup")
        async def startup_event():
            """启动事件"""
            logger.info("API服务器启动中...")
            # 引擎已在主程序中加载，这里可以添加其他初始化逻辑
        
        @self.app.on_event("shutdown")
        async def shutdown_event():
            """关闭事件"""
            logger.info("API服务器关闭中...")
            # 可以在这里添加清理逻辑