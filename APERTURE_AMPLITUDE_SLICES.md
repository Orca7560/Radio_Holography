# 開口面電場の振幅断面（dB）

```bash
python3 Holography.py --in beam.txt --out results --antenna 32 --slice-aperture-amp
```

`--slice-aperture-amp` は振幅断面のみを追加します。従来の `--slice-aperture` でも、位相断面に加えて振幅断面を生成します。YI_Holography.shが従来どおり `--slice-aperture` を渡す場合にも追加されます。

- `results/aperture_amplitude_slice/aperture_amplitude_db_center.png`: 中心を通る断面。左がy=0のx方向、右がx=0のy方向（最寄りの元格子を使用）。
- `results/aperture_amplitude_slice/aperture_amplitude_db_offset.png`: 固定座標が開口半径の半分に最も近い断面。32 mでは約+8 m。左がx方向、右がy方向。実際の固定座標はターミナルとHolography.logに表示します。
- `along_X_fixed_Y/`, `along_Y_fixed_X/`: 開口を横切る各固定座標の全断面。ファイル名に固定座標を含みます。中心断面が遮蔽・支柱にかかる場合は、こちらから比較する断面を選べます。
- `slices.csv`: 全断面の元座標、中心からの半径、振幅、dB振幅、各断面の規格化基準。表示範囲外や開口外の数値も残します。

PDFは同じ相対配置で `results/pdf/aperture_amplitude_slice/` に保存します。

振幅の定義は `20 log10(abs(E_slice) / max(abs(E_slice)))` です。各断面の最大振幅をそれぞれ0 dBとします。中心・中心外れのまとめ図にも同じ規格化を用います。断面内の相対的な振幅変化を比較する表示であり、断面間の絶対振幅差は保持しません。元の振幅と各断面の基準振幅はCSVに残します。正の有限な振幅がない断面はdB値をNaNとして空のグラフを出力します。IFFTで得た元格子の点を黒い丸と実線で結び、追加の補間や平滑化、遮蔽点・開口外の削除は行いません。ゼロ振幅はCSV上で-infとなり、描画ではその点で線を切ります。

横軸は開口面座標[m]、縦軸は規格化振幅[dB]です。縦軸の表示下限は既存の `--db-min` に従います。例えば `--db-min -15` で小さな変化を見やすくできます（このオプションは他のdB図の表示下限も変更します）。CSVの値は下限で切りません。

補助線と灰色領域の意味:

- 黒実線: 開口円との交点。開口半径は32 mアンテナで16 m、34 mアンテナで17 mです。
- 黒破線: 開口半径の0.9倍の円との交点。32 mアンテナでは半径14.4 mです。
- 灰色: 断面が中心正方形を横切る場合に、その中心領域を示します。一辺は `--center-block-size` に従います。支柱の遮蔽を自動判別するものではありません。

半径 `radius` の円を固定座標 `fixed_coordinate` で切るとき、補助線は断面座標の `±sqrt(radius**2 - fixed_coordinate**2)` に描きます。

断面の点間隔は元の開口面格子の間隔です。線は点を結ぶ表示であり、点より細かい構造が測定されたことを意味しません。観測範囲・欠損補間の影響は通常の開口面マップと共通です。遮蔽を避けた複数の断面と振幅マップを併せて確認してください。
