import { defineUserConfig } from "vuepress";
import { viteBundler } from "@vuepress/bundler-vite";
import { defaultTheme } from "@vuepress/theme-default";
import { searchPlugin } from "@vuepress/plugin-search";

export default defineUserConfig({
  lang: "zh-CN",
  title: "SGLang 源码分析",
  description: "逐步深入 SGLang 高性能 LLM 推理框架源码",

  bundler: viteBundler(),

  theme: defaultTheme({
    logo: null,
    repo: "https://github.com/sgl-project/sglang",
    sidebar: [
      {
        text: "总览",
        link: "/",
      },
      {
        text: "阶段一：项目概览与基础架构",
        link: "/01-overview/",
        children: [
          "/01-overview/01-project-intro.md",
          "/01-overview/02-directory-structure.md",
          "/01-overview/03-package-entry.md",
          "/01-overview/04-build-system.md",
          "/01-overview/05-frontend-language.md",
          "/01-overview/06-cli-and-tools.md",
          "/01-overview/07-foundational-concepts.md",
        ],
      },
      {
        text: "阶段二：SRT 核心",
        link: "/02-srt-core/",
        children: [
          "/02-srt-core/01-server-startup.md",
          "/02-srt-core/02-engine-core.md",
          "/02-srt-core/03-api-entrypoints.md",
          "/02-srt-core/04-tokenizer-manager.md",
          "/02-srt-core/05-scheduler.md",
          "/02-srt-core/06-scheduler-components.md",
          "/02-srt-core/07-tp-worker.md",
          "/02-srt-core/08-detokenizer.md",
          "/02-srt-core/09-runtime-context.md",
          "/02-srt-core/10-observability.md",
          "/02-srt-core/11-mooncake-transfer.md",
        ],
      },
      {
        text: "阶段三：模型执行与推理核心",
        link: "/03-model-execution/",
        children: [
          "/03-model-execution/01-model-loading.md",
          "/03-model-execution/02-models.md",
          "/03-model-execution/03-layers.md",
          "/03-model-execution/04-model-executor.md",
          "/03-model-execution/05-sampling.md",
          "/03-model-execution/06-constrained-decoding.md",
          "/03-model-execution/07-compilation.md",
          "/03-model-execution/08-multimodal.md",
          "/03-model-execution/09-weight-sync.md",
          "/03-model-execution/10-jit-kernel.md",
        ],
      },
      {
        text: "阶段四：分布式计算与高级特性",
        link: "/04-distributed-advanced/",
        children: [
          "/04-distributed-advanced/01-distributed-basics.md",
          "/04-distributed-advanced/02-tensor-parallelism.md",
          "/04-distributed-advanced/03-pipeline-data-parallelism.md",
          "/04-distributed-advanced/04-expert-parallelism.md",
          "/04-distributed-advanced/05-pd-disaggregation.md",
          "/04-distributed-advanced/06-kv-cache-transfer.md",
          "/04-distributed-advanced/07-speculative-decoding.md",
          "/04-distributed-advanced/08-ray-dllm.md",
          "/04-distributed-advanced/09-hardware-backends.md",
        ],
      },
      {
        text: "阶段五：内存管理、性能优化与工程扩展",
        link: "/05-memory-performance/",
        children: [
          "/05-memory-performance/01-mem-cache-overview.md",
          "/05-memory-performance/02-radix-cache.md",
          "/05-memory-performance/03-kv-cache-management.md",
          "/05-memory-performance/04-hicache-swa-mamba.md",
          "/05-memory-performance/05-lora.md",
          "/05-memory-performance/06-cuda-kernels.md",
          "/05-memory-performance/07-profiling-config.md",
          "/05-memory-performance/08-batch-overlap-rust.md",
        ],
      },
      {
        text: "阶段六：工程实践与社区贡献",
        link: "/06-engineering/",
        children: [
          "/06-engineering/01-testing.md",
          "/06-engineering/02-ci-cd.md",
          "/06-engineering/03-debugging.md",
          "/06-engineering/04-code-style-env.md",
          "/06-engineering/05-docs-contributing.md",
          "/06-engineering/06-benchmark-tools.md",
        ],
      },
    ],
  }),

  plugins: [searchPlugin({})],
});
