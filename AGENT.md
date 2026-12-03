# 项目规则

## PDF 论文翻译

- 每次翻译 `.pdf` 论文时，先写完整的 `.md` 译文，再由该 Markdown 生成用于展示的 `.html`。`.md` 是译文的唯一内容源。
- HTML 可以添加目录、排版和公式渲染。译文有改动时，先更新 `.md`，再重新生成 `.html`。
- 默认将两份文档保存到原 PDF 所在目录，使用相同的基础文件名。用户指定路径或命名时，按该次要求执行。

## Git 提交

- 在本项目创建 Git 提交时，作者和提交者的名称统一使用 `planckwang`。
- 提交前检查仓库级的 `user.name`，需要时用 `git config --local user.name planckwang` 设置。
