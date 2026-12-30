# Danjiang Bridge Senrin / 淡江大橋千輪

![preview](preview.png)

The Danjiang Bridge up close, with senrin fireworks over it. The tower
is the famous part: an inverted Y, two palms pressed together like
hands in prayer, curving out at the bottom and closing to a point at
the top. That shape took the longest to get right.

淡江大橋近一點的版本，上面放千輪煙火。主塔是重點：倒 Y 雙手合十，
下段兩側弧面外凸、往上收攏合在一起成尖。這個形狀是我改最久的地方。

The bridge builds itself first — deck, palms, cables, lamps — then
little points of light shoot up one by one, burst open, droop, and
fade, bloom after bloom. None of it is a drawn image; the bridge, the
fireworks, even the reflections on the river are all characters from
the code itself.

橋會先自己搭起來，橋面、雙掌、斜索、橋燈依序出現。然後小光點
一顆顆往上竄、到頂爆開、下垂、淡掉，一朵接一朵。畫面裡沒有一張
是畫出來的圖，橋、煙火、連河面倒影，全部都是程式碼的字元拼出來的。

15 seconds, 1080×1920, silent. / 15 秒，1080×1920，無聲。

## How to run / 怎麼跑

1. Download the ZIP
2. Unzip it
3. Double-click `run.bat`

1. 下載 ZIP
2. 解壓縮
3. 雙擊 `run.bat`

Wait a bit and the video opens by itself. It's saved in the `out` folder.
The first run downloads what it needs, so you need internet. After that
it's fast.

等一下，影片會自己打開，檔案在 `out` 資料夾裡。
第一次跑會下載需要的東西，要有網路，之後就快了。

## Run it manually / 手動跑

If you prefer the terminal: / 想自己打指令的話：

```powershell
winget install --id=astral-sh.uv -e
uv venv --python 3.12
uv pip install -r requirements.txt
uv run render.py tamsui_vertical
```

The video lands at `out\formflux_tamsui_vertical.mp4`.
影片會出現在 `out\formflux_tamsui_vertical.mp4`。

## Tweak it / 改改看

Want different colors or more blooms? Change the numbers in
`episodes/tamsui_vertical.py` and run it again.
That's how I did it — change a number, look at the picture.

想換顏色或煙火多一點，改 `episodes/tamsui_vertical.py`
裡的數字再跑一次就好。我也是這樣邊改邊看的。

<sub>Engine: formflux by Sxnjiq, MIT License. The Danjiang Bridge episode is mine. / 引擎 formflux by Sxnjiq，MIT 授權。淡江大橋這支是我寫的。</sub>
