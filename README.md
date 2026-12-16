<div align="center">
<img src="https://raw.githubusercontent.com/ikeboo/Lipla-jp/main/samples/logo.png">
<img src="https://raw.githubusercontent.com/ikeboo/Lipla-jp/main/samples/results.jpg">
</div>
<p align="center"><a href="https://pypi.org/project/lipla-jp/"><img src="https://img.shields.io/pypi/v/lipla-jp" alt="PyPI"></a> <a href="https://github.com/ikeboo/Lipla-jp"><img src="https://img.shields.io/badge/GitHub-Lipla--jp-181717?logo=github&amp;logoColor=white" alt="GitHub"></a> <a href="https://huggingface.co/bukuroo/Lipla-jp"><img src="https://img.shields.io/badge/Hugging%20Face-Lipla--jp-FFD21E?logo=huggingface" alt="Hugging Face"></a> <a href="https://huggingface.co/spaces/bukuroo/Lipla"><img src="https://img.shields.io/badge/Hugging%20Face-Spaces-FFD21E?logo=huggingface" alt="Hugging Face Spaces"></a> <a href="https://colab.research.google.com/drive/1YUG36Q8kpGtsolwp0ZfqqitfIhmMBZ1E?usp=sharing"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a> <a href="https://github.com/ikeboo/Lipla-jp/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a></p>

### 🖐️ What's Lipla?
日本の自動車ナンバープレート認識用Pythonライブラリ。  
高精度、オープンソース、商用利用可能。

### ⚡️ Quick Start
- セットアップ  
    ```sh
    pip install lipla-jp
    # 高速化オプション
    pip install "lipla-jp[webgpu]"
    ```
　　 WebGPU利用時の推論高速化　x3.8 ＠Corei5-1235U, x1.8 @M5Pro

- 検出実行  
  初回のみ[モデルウェイト](https://huggingface.co/bukuroo/Lipla-jp)が自動ダウンロードされます。
    ```python
    import lipla

    rec = lipla.Recognizer()
    results = rec("samples/00.jpg")  # パスまたはcv2image
    ```
- 出力データ
    ```python
    result = results[0]  # 複数の検出結果が格納されています
    result.area  # 世田谷
    result.class_number  # 種別(300)
    result.kana  # かな(あ)
    result.number  # 番号(1234)
    result.plate_image  # 正規化したプレート画像
    result.original_image  # 入力元画像
    result.det_image  # 検出領域を描画した元画像
    result.result_image  # 正規化画像と認識結果の表示画像
    result.visualize()  # 検出画像と認識結果を並べて表示
    ```

### ✏️Tips
認識精度を高めるために入力画像は以下の条件が推奨されます。
- アスペクト比は4:3
- ナンバープレートの幅が画像幅の1/10から1/4、100ピクセル以上


### 🧠 Features
- MIT-licenseで商用利用、再配布可能。  
- 2026年時点で最新の検出、OCRモデルを利用した高精度な認識を実現。  

    |タスク|モデル名|
    |----|----|
    |プレート検出|GTR Pose|
    |OCR|OpenOCRv2 CTC（既定） / AR / PP-OCRv6 medium|
- ONNXベースのライブラリ、PyTorch依存なし

### OCRモデルの切り替え

```python
from lipla import Recognizer

recognizer = Recognizer()  # OpenOCRv2 CTC
recognizer_ar = Recognizer(ocr_mode="ar")  # OpenOCRv2 自己回帰デコーダー
recognizer_v6 = Recognizer(ocr_backend="ppocrv6")
```

OpenOCRv2は文字領域同士の四角形IoUが0.30以上の場合、検出信頼度の高い領域を残してから文字認識を実行します。必要に応じて `ocr_iou_threshold` を調整できます。プレート自体の検出モデルは従来どおりGTR Poseです。

両バックエンドとも、Liplaが切り出したプレートの文字検出入力は長辺384pxが既定です。OpenOCRv2のONNXは高さ・幅が可変で、縦横比を保ち、右端と下端に32の倍数までだけ余白を入れます。細かい文字には `Recognizer(ocr_det_size=512)` などで長辺を調整できます。固定入力のカスタムOpenOCRv2モデルを指定した場合は、そのモデルの入力形状が優先されます。

OpenOCRv2のONNXと辞書は[Hugging Face](https://huggingface.co/bukuroo/OpenOCRv2-ONNX)から初回に取得します。ONNX Runtimeだけで動作し、PyTorchは変換時のみ必要です。

### 📄 License
このプロジェクトは[MIT License](LICENSE)のもとで公開されています。

### 🙏 Acknowledgements
このプロジェクトでは、以下のオープンソースプロジェクトで作成したモデルを利用しています。

- [GTR](https://github.com/Intellindust-AI-Lab/GTR)
- [PaddleOCR](https://github.com/PADDLEPADDLE/PADDLEOCR)
- [OpenOCRv2](https://github.com/YesianRohn/OpenOCRv2)（[公式ウェイト](https://huggingface.co/Yesianrohn/OpenOCRv2)、Apache-2.0）
