# Git 入门指南

## Git 简介

Git 是一个开源的分布式版本控制系统，用于敏捷高效地处理任何或小或大的项目。

### 版本控制

版本控制（Revision control）是一种在开发的过程中用于管理我们对文件、目录或工程等内容的修改历史，方便查看更改历史记录，备份以便恢复以前的版本的软件工程技术。

### 团队协作

Git 支持从单兵作战转换为团队开发。

## Git 安装

1. 访问 [Git 官网](https://git-scm.com/) 下载安装包
2. 按照默认设置安装，一直点下一步即可

![Git安装界面](image.png)

3. 安装完成后，打开命令行（cmd）输入 `git --version` 检查是否安装成功

![Git安装检查](image-1.png)

## Git 基本概念

Git 有三个主要区域：
1. 工作区：当前正在编辑的文件
2. 暂存区：准备提交的文件
3. 版本库：已经提交的文件

![Git工作流程](image-2.png)

### 托管平台

- 局域网(内网)
  - GitLab
- 公网（外网）
  - GitLab
  - GitHub
  - Gitee（码云）

## Git 基本操作（在Git Bash中的命令行操作）

### 1. 设置用户签名

签名的作用是用来标识用户，以区分不同的开发人员。

```
git config --global user.email "you@example.com"
git config --global user.name "Your Name"
```

### 2. 初始化仓库

在希望被 Git 管理的文件夹根目录下执行：

```
git init
```

### 3. 添加文件到暂存区

```
git add <文件名>    # 添加单个文件
git add <文件夹名>/ # 添加文件夹
git add .           # 添加所有文件
git add --all       # 添加所有文件（与 git add . 相同）
```

### 4. 提交更改

```
git commit -m "提交说明"
```

### 5. 推送到远程仓库

```
git push
```

### 6. 查看状态

```
git status
```

### 7. 查看提交历史

```
git log
```

### 8. 撤销操作

Git 提供了 `git revert` 和 `git reset` 两个命令来撤销操作：

![git revert 和 git reset](image-3.png)

## 分支管理

### 1. 创建分支

```
git branch <分支名>
```

例如，创建一个名为 "dev" 的新分支：

```
git branch dev
```

![创建新分支](image-5.png)

### 2. 切换分支

```
git checkout <分支名>
```

### 3. 合并分支

切换到目标分支，然后使用以下命令合并其他分支：

```
git merge <要合并的分支名>
```

例如，将 "dev" 分支合并到 "master" 分支：

```
git checkout master
git merge dev
```

![合并分支](image-4.png)

### 4. 删除分支

```
git branch -d <分支名>
```

### 常见的多分支策略

- 特性分支（Feature Branches）：为每个新功能创建一个分支，开发完成后合并回主分支。
- 发布分支（Release Branches）：用于准备发布版本的分支，可以进行最后的测试和修复。
- 热修复分支（Hotfix Branches）：用于快速修复生产环境中的紧急问题，修复后立即合并回主分支和发布分支。
- 开发分支（Development Branch）：作为日常开发的基础，所有特性分支都从这个分支创建和合并。

## 远程仓库操作

以内部自建 GitLab 为例：http://gitlab.idrl.ac.cn:88

### 配置 SSH keys

1. 在终端使用命令生成 SSH 密钥：

```
ssh-keygen -t rsa -C "你的邮箱"
```

![生成 SSH 密钥](image-9.png)

2. 打开 `C:\Users\用户\.ssh` 文件夹，找到其中类型为 `.pub` 的文件，使用文本编辑器打开。

### 创建仓库

1. 登录 GitLab 并创建空白代码仓库

![创建仓库步骤 1](image-6.png)
![创建仓库步骤 2](image-7.png)
![创建仓库步骤 3](image-8.png)

### 推送项目

1. 设置本地仓库和远程仓库的连接：

```
git remote add origin git@gitlab.idrl.ac.cn:idrl_learn/gitlearn/gitlearn.git
```

2. 提交本地仓库更改：

```
git add .
git commit -m "本次更改描述"
```

3. 推送代码到远程仓库：

```
# 第一次推送
git push --set-upstream origin --all

# 之后的推送
git push
```

### 多人协作

多人共同开发一个项目时，可视情况选择**单分支**或者**多分支**策略。

#### 单分支策略

A 和 B 共用同一个分支开发。推送代码前需要先拉取最新代码：

```
git pull
git push
```

#### 多分支策略

A 和 B 使用不同分支开发，开发过程中提交和推送没有冲突，合并时直接合并分支。

#### 建议

尽量避免 A 和 B 同时操作一个文件，把功能细分，成员分工明确，可减少合并代码时冲突。

## Git 图形化工具和插件（图形化界面GUI，IDE插件/扩展）

### SourceTree（GUI图形化插件）

![SourceTree 界面](image-10.png)

### GitLens（VScode中的扩展）

![GitLens 界面](image-12.png)

### Git Graph（VScode中的扩展）

## 高级技巧

### 1. 撤销修改
- 撤销工作区修改：`git checkout -- <文件名>`
- 撤销暂存区修改：`git reset HEAD <文件名>`

### 2. 版本回退
```
git reset --hard <commit_id>
```

### 3. 解决冲突
当合并分支出现冲突时，手动编辑冲突文件，然后：
```
git add <冲突文件>
git commit -m "解决冲突"
```

## 最佳实践

1. 经常提交，保持小型、独立的提交
2. 使用有意义的提交信息
3. 使用分支进行功能开发和实验
4. 定期从主分支更新你的功能分支
5. 在合并前进行代码审查
