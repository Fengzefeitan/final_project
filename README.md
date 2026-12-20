# Final Project - Multimodal Retrieval

本项目完成 OpenCLIP ViT-B-32 的图像编码、文本编码、图文相似度和对称对比损失，并部署为 Django 图文检索 Web App，支持文字搜图片和上传图片搜文字。

## 环境依赖

使用 Python 3.9 或更新版本，需要 NumPy、Pillow 和 Django：

```bash
python -m pip install -r requirements.txt
```

## 课程材料说明

完整权重 `openclip.npz` 由课程材料提供，需放在项目根目录后才能运行。由于文件体积较大（584 MB），本仓库未上传。  
`demo_data/` 和 `results/` 已包含在仓库中，可直接用于演示检索结果。

## 命令行运行与检查

在项目根目录运行：

```bash
python -B test.py --check
python -B test.py --text "a person riding a bicycle"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python -B test.py --text "a basketball player" --output results
```

## 运行 Web App

确保 `openclip.npz` 与 `demo_data/` 位于项目根目录，然后：

```bash
cd webapp
python manage.py migrate
python manage.py runserver
```

浏览器打开：

```text
http://127.0.0.1:8000/
```

页面支持：
- 文字搜图片：输入 `a panda` 等查询，返回匹配图片、caption、headline 和相似度分数。
- 上传图片搜文字：上传图片后返回最匹配的 caption 和 headline。

说明：第一次搜索需要加载 584 MB 的 `openclip.npz` 并编码图库特征，因此耗时较长；后续请求复用内存缓存。

## 完成内容

- TODO-01 ～ TODO-06：复用 Project 1 已完成的 `image_encoder.py` 图像编码器。
- TODO-07：`text_encoder.py` 文本编码器，包含 12 层因果 Transformer 与 EOT 池化。
- TODO-08：`clip.py` 中的图文相似度矩阵计算。
- TODO-09：`clip.py` 中的对称 CLIP 对比损失。
- Web App：Django 页面 + `services.py` 检索服务 + 图片上传与文字搜索。

## 主要维度变化

- 图像输入：`[B, 3, 224, 224]`
- Patchify 后：`[B, 49, 3072]`
- 图像 Token：`[B, 50, 768]`
- 图像输出：归一化 `[B, 512]`
- 文本输入：`[B, 77]`
- 文本 Transformer 输出：`[B, 77, 512]`
- EOT 池化与投影后：归一化 `[B, 512]`
- 图文相似度矩阵：`[N, M]`

## 检查结果

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
T2I-01 ~ T2I-05 PASS
I2T-01 ~ I2T-05 PASS
Passed 10/10 curated examples
```

## 调试记录

1. 复用 Project 1 的 `image_encoder.py` 后，图像塔部分直接通过。
2. 文本塔中使用 `causal=True` 运行 12 层 Transformer，确保每个位置只能看到自己和之前的 token。
3. EOT 池化时用 `np.argmax(row == 49407)` 定位每个样本第一个 EOT token，再取对应向量并投影到 512 维共享空间。
4. CLIP 损失中对图像到文本和文本到图像两个方向分别计算交叉熵，再取平均。
5. 对所有输出向量做 L2 单位化，保证相似度为余弦相似度。
6. Web App 中增加 `_gallery_cache` 缓存图库特征，避免每次请求重复编码。
