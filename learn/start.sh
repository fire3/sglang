#!/bin/bash
# SGLang 源码分析文档 — 一键启动脚本
# 用法: bash start.sh [dev|build]

set -e

cd "$(dirname "$0")"
ACTION="${1:-dev}"

# 检查 node
if ! command -v node &> /dev/null; then
    echo "❌ 需要 Node.js，请先安装：https://nodejs.org/"
    exit 1
fi
echo "✓ Node.js $(node --version)"

# 优先用 pnpm，其次 npm
PKG_CMD="npm"
if command -v pnpm &> /dev/null; then
    PKG_CMD="pnpm"
fi
echo "✓ 包管理器: $PKG_CMD $($PKG_CMD --version)"

# 安装依赖（如已安装则跳过）
if [ ! -d "doc/node_modules" ]; then
    echo ""
    echo "📦 安装 VuePress 依赖..."
    cd doc
    $PKG_CMD add vuepress @vuepress/theme-default @vuepress/plugin-search
    cd ..
    echo "✓ 依赖安装完成"
else
    echo "✓ 依赖已就绪"
fi

echo ""
case "$ACTION" in
    dev)
        echo "🚀 启动开发服务器..."
        echo "   访问地址: http://localhost:8080"
        echo "   按 Ctrl+C 停止"
        echo ""
        cd doc
        $PKG_CMD vuepress dev
        ;;
    build)
        echo "🏗️  构建静态站点..."
        cd doc
        $PKG_CMD vuepress build
        echo "✓ 构建完成！输出目录: doc/.vuepress/dist/"
        ;;
    *)
        echo "用法: $0 [dev|build]"
        echo "  dev   启动开发服务器（默认）"
        echo "  build 构建静态站点"
        exit 1
        ;;
esac
