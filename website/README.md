# 个人落地页

精美的单页个人作品集网站，纯 HTML / CSS / JavaScript 构建，无需构建工具。

## 预览

在项目根目录启动本地服务器：

```bash
cd website
python3 -m http.server 8080
```

然后在浏览器打开 [http://localhost:8080](http://localhost:8080)。

## 自定义

编辑 `index.html` 中的以下内容即可 personalize：

| 区域 | 修改位置 |
|------|----------|
| 姓名与头衔 | Hero 区块 `.hero__title`、`.hero__subtitle` |
| 关于我 | `#about` 段落文字 |
| 技能标签 | `#skills` 各卡片 |
| 项目作品 | `#projects` 各卡片 |
| 联系方式 | `#contact` 邮箱与社交链接 |

## 特性

- 极光渐变背景 + 玻璃拟态卡片
- 滚动渐入动画、数字计数器、技能进度条
- 响应式布局，支持移动端汉堡菜单
- 桌面端鼠标跟随光晕效果
- 联系表单（前端演示，可接入后端 API）
