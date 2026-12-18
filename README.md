# atoto

双机《冒险岛》经典版纯视觉自动化机器人骨架：**画面只来自只读共享内存，按键只经回环 TCP HID 网关**。
本仓库按 `SKILL.md`（`mxd-kvm-bot-blueprint`）的 Step 2 目录结构与 Phase 1–8 分阶段实现，当前为可运行骨架。

## 安全红线（全仓库强制，由 `tests/test_isolation.py` 静态扫描）

- 生产代码零本地合成输入：无 `SendInput` / `keybd_event` / `SetCursorPos`；
- 生产代码零本地抓屏：无 `mss` / `BitBlt` / `ImageGrab`；
- 共享内存只以 `SharedMemory(name=..., create=False)` 附着，仅 `close()`，绝不 `create` / `unlink`；
- 生产代码零游戏内存读取：无 `ReadProcessMemory` / `pymem`；
- 所有 HID 写入经 `CharacterActions`，异常与退出路径都会 `release_all()`；
- 控制面与 HID/Override 只绑定回环地址，并校验 `Host` / `Origin` / `Sec-Fetch-Site`。

## 目录结构

```text
config/            bot_config.json / physics_profile.json / map_ocr_aliases.json
data/maps/         示例地图 JSON + canvas PNG（可替换为 WZ 导出）
kvm/               shm_capture（只读双缓冲防撕裂）+ hid_client（NDJSON）+ character_actions + override_server
map_data/          map_loader / ocr_worker（子进程）/ map_reader / minimap_tracker（60 Hz 定位）
navigation/        physics / platform_graph / path_planner / navigator / world_graph / world_navigator
vision/            yolo_detector / cv_interframe_tracker / hybrid_pipeline / facing_detector / status_bar_reader
combat/            attack_skills / combat_engine（反震荡、巡扫、hold-attack）
web/               server（本地 REST + 静态页）/ runtime_engine（线程编排、快照、租约）/ static
tests/             合成 SHM + Mock HID 网关的全套单测（无需真机）
run_bot.py         CLI 入口，SIGINT/SIGTERM 优雅退出
```

## 启动

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python run_bot.py --check                 # 只校验配置
python run_bot.py                         # 正式运行（默认 http://127.0.0.1:8080）
python run_bot.py --dry-run               # 仅控制面，等待共享内存
python run_bot.py --shm-name LocalKVM_Frame_v1 --hid-host 127.0.0.1 --hid-port 24900
python run_bot.py --duration 20 --print-state   # 冒烟：跑 20 秒后打印状态并退出
```

常用参数：`--no-web`、`--no-override`、`--no-combat`、`--web-port`、`--shm-timeout`、`--log-level`。

## 控制面 API

| 端点 | 说明 |
| --- | --- |
| `GET /api/state` | 全量状态快照（采集/定位/战斗/网关/override） |
| `GET /api/logs?limit=` | 环形日志（凭据自动脱敏） |
| `GET /api/topology` | 平台/绳索/传送门/边/刷怪点（静态） |
| `GET /api/topology/live` | ≥15 Hz 轻量动态位置 |
| `GET /api/frame` | JPEG；`204` 无变化；override 时 `204 + X-Override-Active: 1`；未就绪 `503` |
| `GET /api/minimap_frame` | 小地图裁剪 JPEG |
| `POST /api/command` | 白名单动作：`set_combat`/`set_mode`/`set_patrol`/`set_vision`/`set_physics`/`set_skill`/`set_map`/`set_tour`/`release_all`/`key_test`/`frame_lease`/`stop_navigation` |

## 小游戏高优接管协议（`127.0.0.1:24910`，NDJSON）

```json
{"op":"start","ttl_ms":2000,"mouse_mode":"absolute","game_type":"rhythm","phase":"play"}
{"op":"heartbeat","noreply":true}
{"op":"move_px","x":640,"y":360,"width":1280,"height":720,"noreply":true}
{"op":"click","button":"left"}
{"op":"end"}
```

`start` 会打断 bot 的 sleep、释放全部按键、切换鼠标模式；看门狗（30 ms）与断连 `finally` 会自动释放并恢复。

## 验证

```bash
python -m unittest discover -s tests -v      # 137 项单测
node --check web/static/app.js               # 前端语法
grep -rnE "SendInput|SetCursorPos|mss\\.|ReadProcessMemory" kvm map_data navigation vision combat web run_bot.py
```

已验证的端到端行为（合成 SHM 生产者，无真机）：采集 50+ FPS、防撕裂零丢帧、小地图 canvas 匹配 0.98、
世界坐标与平台解析、`/api/frame` 200 JPEG、override 期间 `204 + X-Override-Active: 1` 且采集暂停、`end` 后自动恢复。

## 需要在真机校准的配置

- `shm.name` / `hid.host:port` / `override_server.host:port`
- `minimap.roi`（小地图在屏幕上的归一化矩形）与 `map_data.title_roi`
- `status_bar.roi`、`status_bar.bar_max_px`
- `vision.model_path`（YOLO 权重）与 `vision.player_anchor`（角色在画面中的锚点比例）
- `physics_profile.json`（重力/跳跃/移速/`feet_offset`/`obs_lag_sec`）

## 假设与偏差（SKILL.md 未写明处的最保守补全）

1. **HID 网关报文字段**：SKILL 只约定 NDJSON + `TCP_NODELAY`，本实现取 `{"op":"input","events":[...]}`、
   `{"op":"release_all"}`、`{"op":"mouse_mode"}`、`{"op":"status"}`、`{"op":"move_px"}`；字段名可在 `kvm/hid_client.py` 一处调整。
2. **小地图 `2^mag` 语义**：严格按 SKILL 公式 `(dx_native + 0.5) * scale - center_x`，因此 `dx_native` 取
   **canvas 单元格索引**（相对 canvas 原点，`+0.5` 为格心）；`centerY`/`feet_offset` 同理。示例地图已按此校准。
3. **怪物世界坐标**：YOLO 只给屏幕像素，缺少相机标定，暂用 `player_anchor`（默认 `nx=0.5, ny=0.62`）+ 屏幕偏移线性映射，
   并按 `obs_lag_sec` 做滞后补偿；真实项目应替换为相机矩阵标定。
4. **YOLO 后端**：`ultralytics`（CUDA FP16）优先，其次 `onnxruntime`（CUDA/DirectML/CPU），缺依赖时降级为 stub（不报错、只返回空检测）。
5. **OCR**：`rapidocr_onnxruntime` 可选；缺失时 worker 仍启动但标记 `available=false`，主循环永不阻塞。
6. **示例地图**：`data/maps/100000000.json`、`100000001.json` 与 canvas PNG 为演示数据，数值自洽但与真实 WZ 无关。
7. **控制面安全**：仅允许 `127.0.0.1`/`localhost`/`::1`；未实现 HTTPS 与鉴权（回环场景按 SKILL 视为可信）。
8. **未包含**：Tkinter 主控台、DPAPI 重连控制器、Win32 抓屏/输入驱动（这些属于本骨架刻意排除的本地路径）。
