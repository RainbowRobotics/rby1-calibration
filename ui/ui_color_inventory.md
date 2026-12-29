# UI 색 목록 정리 (1단계, 2026-12-02)

`main_ui.py`, `ui/*.py`, `ui/dark_theme.qss`(2026-12-02에 `config/ui_config/`에서 옮김)에 쓰인 색을 모두 세어 `.claude/rules/ui.md`의 토큰과 대응시킨 표다. 위젯 코드의 색은 아직 고치지 않았다.

## 확정된 결정 (2026-12-02, 사용자: C 항목 모두 ★ 추천대로)

| 항목 | 결정 |
|---|---|
| B 전체 | 표의 "합칠 토큰"대로 합친다 |
| C-1 | 버튼 테두리 `#111111`·`#000000` → surface.base. 메인 탭 바: 글자 text.secondary, 바탕 surface.panel, hover surface.raised, 선택 밑줄 tone.section |
| C-2 | 연결 버튼: 미연결 status.warning(검정 글자 유지), 연결 중 status.running, 연결됨 neutral 바탕. Step2 계산 중 → status.running |
| C-3 | 마법사 상태 색을 규칙 status 색으로 통일 |
| C-4 | 새 토큰 `control.check.*` 5개 (아래 값) |
| C-5 | `#2979ff` 제목류 → tone.section, 수치류 → tone.value. `#00838f` 재연결 버튼 → move, SpinBox 눌림 → primary pressed. `#666666`·`#777777` → 새 토큰 `surface.border_focus` `#777777`. `#ff5500` 온도 → tone.value. 모니터 ON 버튼 → save |
| C-6 | 새 토큰 `text.emphasis` `#dddddd`, `text.on_save` `#000000`, `surface.video` `#000000` |

- C-2 "연결됨"은 추천 안에 두 갈래(success 테두리·글자 / neutral 바탕)가 있었다. 지금 회색(`#757575`)과 가장 가까운 neutral 바탕을 골랐다. 다르게 원하면 이 줄만 바꾸면 된다.
- `control.check.*` 값: `text` `#80d8ff`(체크된 글자, 강조 상자 글자·hover 테두리), `border` `#40c4ff`(표시칸 hover·체크 테두리), `fill` `#0091ea`(체크된 표시칸, 강조 상자 테두리), `fill_hover` `#00b0ff`, `box` `#0d2744`(강조 상자 바탕). 표시칸 바탕 `#212121`은 surface.input으로 합친다.
- 새 이름(`control.check.*`, `surface.border_focus`, `text.emphasis`, `text.on_save`, `surface.video`)은 report 명칭 사전에 올려야 한다 (노션·볼트는 사용자가 요청할 때만 기록).

- 재현: `python3 -I scratch/ui_color_scan.py .` (6자리·3자리 hex, `QColor(r,g,b)`, `white`/`black`, `Qt.white/black`을 센다. JSON 출력)
- 세지 않은 것: `config/ui_config/*.yaml`, 그래프(matplotlib) 색, 이미지 파일.

## 요약

| 구분 | 색 수 | 쓰인 횟수 |
|---|---|---|
| 전체 | 89 | 665 |
| A. 규칙 토큰과 같은 값 | 43 | 513 |
| B. 기존 토큰으로 합칠 후보 (화면 변화 작음) | 25 (+6 일부) | 85 |
| C. 결정 필요 (새 토큰 또는 눈에 띄는 변화) | 15 (+6 일부) | 67 |

- "+6 일부": `#757575`, `#ffb74d`, `#d35400`, `#1f1f1f`, `#212121`, `#ffeb3b`는 쓰임에 따라 B와 C로 나뉜다.

- 규칙 표의 토큰 43개는 모두 코드 어딘가에 쓰이고 있다. 하지만 같은 역할에 규칙 밖 색이 함께 쓰인다.
- 상태 색이 두 벌이다. 메인 화면은 규칙 값(`#1e88e5` / `#00e676` / `#ff1744`), 마법사는 `#2196f3` / `#4caf50` / `#f44336`을 쓴다 (C-3).
- 규칙 위반으로 보이는 쓰임: 연결 중·계산 중 버튼이 주황이다 (규칙 9장 "진행 중 상태를 주황으로 하지 말 것"). 연결 중 색도 메인 `#ffb74d`, 마법사 `#d35400`로 서로 다르다 (C-2).

## A. 규칙 토큰과 같은 값 (43색, 513회)

| hex | 토큰 | 횟수 | 파일 | 쓰인 속성 |
|---|---|---|---|---|
| `#ffffff` | text.strong | 135 | main_ui 63, wizard 51, qss 19, 기타 2 | 글자 133, 테두리 1 |
| `#dddddd` | (이름 없음) 마법사 굵은 본문 | 27 | wizard 23, main_ui 3, step_progress 1 | 글자 |
| `#2a2a2a` | surface.raised | 24 | main_ui 10, qss 8, wizard 5, busy 1 | 바탕 |
| `#00e5ff` | tone.value | 23 | wizard 10, main_ui 7, qss 5, monitor 1 | 글자 19, 테두리 2, QColor 1, 선택 글자 1 |
| `#1e88e5` | status.running = primary | 23 | wizard 14, qss 5, busy 2, 기타 2 | 바탕 16, 글자 4, 테두리 2 |
| `#ff9800` | status.warning | 19 | wizard 11, main_ui 6, 기타 2 | 글자 17, 바탕 2 |
| `#000000` | (이름 없음) save 글자 검정 | 17 | main_ui 8, wizard 6, qss 3 | 글자 10, 영상 바탕 5, 버튼 테두리 2 |
| `#444444` | surface.border_strong | 17 | main_ui 9, wizard 5, qss 2, step 1 | 테두리 |
| `#2b5278` | move | 16 | main_ui 11, wizard 5 | 바탕 |
| `#333333` | surface.border | 14 | qss 9, main_ui 3, wizard 2 | 테두리 13, 바탕 1 |
| `#448aff` | tone.section | 13 | wizard 11, qss 2 | 글자 9, 바탕 2, 테두리 2 |
| `#00e676` | status.success | 12 | main_ui 8, wizard 3, step 1 | 글자 11, QColor 1 |
| `#2d2d2d` | surface.divider | 12 | qss 7, main_ui 3, wizard 2 | 테두리 11, 격자 1 |
| `#546e7a` | neutral | 12 | wizard 6, qss 3, main_ui 2, monitor 1 | 바탕 |
| `#1e1e1e` | surface.input | 12 | wizard 6, qss 6 | 바탕 |
| `#9e9e9e` | text.muted = status.idle | 11 | wizard 5, main_ui 2, monitor 2, 기타 2 | 글자 |
| `#43a047` | run | 11 | wizard 7, qss 3, main_ui 1 | 바탕 9, 글자 2 |
| `#ff1744` | status.error | 10 | main_ui 9, step 1 | 글자 9, QColor 1 |
| `#ffd700` | tone.headline | 9 | wizard 7, main_ui 1, qss 1 | 글자 |
| `#4caf50` | run hover | 9 | wizard 7, monitor 1, qss 1 | 글자 8, 바탕 1 |
| `#b0bec5` | text.secondary | 7 | main_ui 3, wizard 2, qss 2 | 글자 |
| `#fb8c00` | save | 7 | wizard 5, main_ui 2 | 바탕 5, 글자 2 |
| `#2196f3` | primary hover | 7 | wizard 6, qss 1 | 글자 5, 바탕 2 |
| `#e53935` | danger | 7 | wizard 6, qss 1 | 바탕 |
| `#616161` | text.disabled | 6 | wizard 3, qss 2, step 1 | 글자 4, 테두리 2 |
| `#1a1a1a` | surface.panel | 6 | qss 5, wizard 1 | 바탕 |
| `#121212` | surface.base | 6 | qss 6 | 바탕 |
| `#34495e` | default hover | 5 | main_ui 3, wizard 1, qss 1 | 바탕 |
| `#ff5252` | tone.guide | 5 | wizard 4, main_ui 1 | 글자 |
| `#e0e0e0` | text.primary | 5 | qss 4, wizard 1 | 글자 4, 밑줄 1 |
| `#262626` | disabled 바탕 | 4 | qss 3, wizard 1 | 바탕 |
| `#388e3c` | run pressed | 3 | main_ui, wizard, qss 각 1 | 바탕 |
| `#263238` | 표 헤더 / 선택 바탕 | 3 | qss 3 | 바탕 |
| `#ef5350` | danger hover | 2 | main_ui 1, qss 1 | 글자 1, 바탕 1 |
| `#d84315` | apply | 2 | main_ui 1, qss 1 | 바탕 |
| `#d32f2f` | danger pressed | 2 | main_ui 1, qss 1 | 바탕 |
| `#37474f` | neutral pressed | 2 | main_ui 1, qss 1 | 바탕 |
| `#78909c` | neutral hover | 2 | qss 2 | 테두리 1, 바탕 1 |
| `#bf360c` | apply pressed | 2 | qss 2 | 테두리 1, 바탕 1 |
| `#2c3e50` | default | 1 | qss 1 | 바탕 |
| `#1a252f` | default pressed | 1 | qss 1 | 바탕 |
| `#1565c0` | primary pressed | 1 | qss 1 | 바탕 |
| `#e64a19` | apply hover | 1 | qss 1 | 바탕 |

값은 맞지만 역할이 어긋난 쓰임 (2단계에서 역할에 맞게 옮길 대상):
- `#4caf50`(run hover)를 완료 글자로 8번, `#2196f3`(primary hover)를 진행 중 글자로 5번 쓴다. 마법사 상태 색 문제(C-3)와 같은 뿌리다.
- `#000000`이 save 글자 말고도 영상 칸 바탕(5)과 버튼 hover·pressed 테두리(qss 2)로 쓰인다. 이름 없는 두 값(`#dddddd`, `#000000`)은 C-6에서 이름을 정해야 한다.

## B. 기존 토큰으로 합칠 후보 (85회)

밝기·색조 차이가 작아 같은 역할 토큰으로 합쳐도 화면이 거의 같다고 본 것이다. 한 색이 여러 역할로 쓰이면 역할별로 나눴다.

| hex | 횟수 | 쓰는 곳 | 합칠 토큰 |
|---|---|---|---|
| `#f44336` | 11 | 오류 글자 (카메라 탭 안내, 마커 BAD, 마법사 failed) | status.error `#ff1744` (마법사분은 C-3과 함께) |
| `#27ae60` | 9 | 시작 버튼 바탕 (JOINT/MARKER START, RESULT, FULL AUTO START, STEP1.5 START) | run `#43a047` |
| `#aaaaaa` | 8 | 마법사 단계 상태 글자, Step2 헤드 상태 | status.idle `#9e9e9e` |
| `#757575` | 5 | 비활성 글자 (마법사 다음·시작, 그래프 이전·다음, APPLY 비활성) | text.disabled `#616161` (연결됨 바탕 2회는 C-2) |
| `#d35400` | 4 | APPLY 버튼 바탕 3 (Full Auto, Step1.5, Step2 홈 반영), 상태 글자 1 | apply `#d84315` (연결 중 1회는 C-2, 상태 글자 1회는 status.warning) |
| `#c0392b` | 4 | STOP MOTION, HOME RESET, STEP2 STOP 바탕 3, 상태 글자 1 | danger `#e53935` / 글자는 status.error |
| `#b71c1c` | 1 | QUIT 버튼 | danger `#e53935` |
| `#2e7d32` | 2 | Step2 Calculate 버튼 (계산 끝난 뒤 복구) | run `#43a047` |
| `#66bb6a` | 1 | 간격 OK 큰 글자 | status.success `#00e676` |
| `#ffca28` | 1 | Step1.5 직교 오차 글자 | status.warning `#ff9800` |
| `#ffb74d` | 2 | "노출 저장 안 됨" 글자 | status.warning `#ff9800` (연결 중 1회는 C-2) |
| `#cccccc` | 2 | 오프셋 적용 체크박스, Step2 샘플 수 글자 | text.primary `#e0e0e0` |
| `#888888` | 2 | 그래프 칸·라이브 영상 칸 빈 안내 글자 | text.muted `#9e9e9e` |
| `#f5f5f5` | 1 | 로그(QTextEdit) 글자 | text.primary `#e0e0e0` |
| `#1c1c1c` | 1 | 오프셋 입력칸 바탕 | surface.input `#1e1e1e` |
| `#2b2b2b` | 1 | 언어 콤보 바탕 | surface.raised `#2a2a2a` |
| `#303030` | 1 | 다이얼로그 입력칸 focus 바탕 | surface.raised `#2a2a2a` |
| `#3a3a3a` | 2 | SpinBox 화살표 hover | surface.raised `#2a2a2a` |
| `#212121` | 1 | 체크박스 표시칸 바탕 (qss) | surface.input `#1e1e1e` (마법사분은 C-4) |
| `#222222` | 2 | 비활성 버튼 바탕 (마법사 다음, 상태 토글) | disabled 바탕 `#262626` |
| `#151515` | 1 | SpinBox 비활성 바탕 | disabled 바탕 `#262626` |
| `#3e2723` | 1 | APPLY 비활성 바탕 | disabled 바탕 `#262626` (규칙: 비활성은 역할과 무관) |
| `#2e1c18` | 1 | APPLY 비활성 테두리 | surface.border `#333333` |
| `#282828` | 1 | SpinBox 비활성 테두리 | surface.border `#333333` |
| `#1f1f1f` | 1 | 비활성 버튼 테두리 | surface.border `#333333` (메인 탭 바탕 1회는 C-1) |
| `#3d3d3d` | 9 | 진행바 테두리, 스크롤바 손잡이, 그래프 버튼·제목 테두리, 상태 토글 테두리 | surface.border_strong `#444444` |
| `#555555` | 5 | GroupBox 테두리, 토글 hover 테두리 / 비활성 글자 / 취소 버튼 바탕 | border_strong / text.disabled / neutral `#546e7a` |
| `#90a4ae` | 1 | 그래프 이전 버튼 hover 테두리 | neutral hover `#78909c` |
| `#42a5f5` | 1 | 그래프 다음 버튼 테두리 | primary `#1e88e5` |
| `#64b5f6` | 1 | 그래프 다음 버튼 hover 테두리 | primary hover `#2196f3` |
| `#ffeb3b` | 2 | 개요 제목, 언어 선택 제목 | tone.headline `#ffd700` (모니터 ON 버튼 1회는 C-5) |

## C. 결정 필요 (67회)

각 항목에 추천(★)을 붙였다. 2026-12-02에 모두 ★로 확정했다 (위 "확정된 결정").

**C-1. 버튼 기본 테두리 `#111111` (33회)과 메인 탭 바 색**
- `#111111`: QSS 기본 `QPushButton`과 main_ui 인라인 버튼 대부분의 1px 테두리. hover·pressed는 `#000000`.
  - ★ (a) surface.base `#121212`로 합침: 한 단계 차이라 눈으로 구분되지 않고 새 토큰이 필요 없다.
  - (b) 새 토큰 `button.border` `#111111` 추가.
- 메인 탭 바(`QTabWidget#mainTabs`): 글자 `#bdbdbd`, 바탕 `#1f1f1f`, hover `#2f3b45`, 선택 밑줄 `#90caf9`. `#90caf9`는 마법사 GroupBox 제목 글자로도 1번 쓰인다.
  - ★ (a) 기존 토큰으로: 글자 → text.secondary, 바탕 → surface.panel, hover → surface.raised, 밑줄·제목 → tone.section `#448aff`. 밑줄이 연한 하늘색에서 진한 파랑으로 바뀐다.
  - (b) 새 토큰 묶음 `tab.*` 4개 추가 (화면 그대로).

**C-2. 연결 버튼 상태 색** (`#757575`, `#ffb74d`, `#d35400` 일부, `#ff9800`)

| 상태 | 메인 상단 버튼 | 마법사 연결 버튼 |
|---|---|---|
| 미연결 | `#ff9800` + 검정 글자 | `#ff9800` + 검정 글자 |
| 연결 중 | `#ffb74d` + 검정 글자 | `#d35400` + 흰 글자 |
| 연결됨 | `#757575` | `#757575` |

- ★ (a) 미연결 → status.warning(그대로), 연결 중 → status.running `#1e88e5`, 연결됨 → status.success `#00e676` 테두리·글자 또는 neutral 바탕. 규칙 9장(진행은 파랑)에 맞고 두 화면이 같아진다.
- (b) 지금 색을 살리고 `connection.*` 새 토큰 3개 추가. 이 경우 규칙 9장과 충돌한다.
- 같은 문제로 Step2 Calculate의 계산 중 바탕 `#f57c00`(1회)도 status.running으로 옮길지 함께 정한다.

**C-3. 마법사 상태 색 두 벌째** (`#2196f3` 진행, `#4caf50` 완료, `#f44336` 실패)
- `EXPOSURE_MOTION_STYLES`, `GRIPPER_POSE_STYLES`, 마법사 단계 상태 글자, `marker_monitor_panel` OK·BAD.
- ★ (a) 규칙 상태 색으로 통일: 완료 글자가 차분한 초록(`#4caf50`)에서 밝은 초록(`#00e676`)으로 바뀌는 것이 가장 눈에 띈다.
- (b) 마법사 전용 상태 색을 규칙에 따로 올림.

**C-4. 체크박스 색** (`#80d8ff`, `#40c4ff`, `#0091ea`, `#00b0ff`, `#0d2744`, 마법사 `#212121`)
- QSS 전역 체크박스와 마법사 "노출 확인" 체크박스(파란 상자 모양)에 쓴다.
- (a) tone.value `#00e5ff`(글자·테두리)와 primary `#1e88e5`(체크된 칸)로 합침: 연한 하늘색 계열이 시안·파랑으로 바뀐다.
- ★ (b) 새 토큰 묶음 `control.check.*`(글자, 테두리, hover 테두리, 체크 바탕, 체크 hover 바탕, 강조 상자 바탕)으로 유지. 체크박스는 버튼과 다른 부품이라 값을 따로 두는 편이 덜 어색하다.

**C-5. 한두 번 쓰인 특수 색**
- `#2979ff` (5회): Status 라벨, 헤드 표 제목, Step2 설정 GroupBox 제목 → ★ tone.section `#448aff`. 캡처 수·예상 샘플 수 → ★ tone.value `#00e5ff`.
- `#00838f` (3회): 카메라 재연결 버튼 바탕 → ★ move `#2b5278` (규칙상 연결은 move). SpinBox 화살표 눌림 → ★ primary pressed `#1565c0`.
- `#666666` 콤보 hover 테두리, `#777777` 입력칸 focus 테두리 → ★ 새 토큰 `surface.border_focus` `#777777` 하나로 합침 / 또는 둘 다 border_strong(hover·focus 표시가 사라짐).
- `#ff5500` 카메라 온도 글자 → ★ tone.value `#00e5ff` (측정값) / 또는 status.warning.
- `#ffeb3b` 마커 모니터 ON 버튼 바탕(검정 글자) → ★ save `#fb8c00` / 또는 primary(선택된 토글은 규칙상 primary).

**C-6. 이름 없는 값에 토큰 이름 붙이기** (명칭 사전 등록 필요)
- `#dddddd` 마법사 굵은 본문 (27회) → 제안 이름 `text.emphasis`.
- `#000000` save 글자 (10회) → 제안 `text.on_save`. 영상 칸 바탕 (5회) → 제안 `surface.video`.

## 다음 단계로 넘길 것
- 새 토큰은 `.claude/rules/ui.md` 표에 반영했다.
- 2단계(2026-12-02 완료): `ui/theme.yaml` 토큰 56개, `ui/dark_theme.qss`는 hex 0개(모두 `{{토큰}}`), 역할 속성 선택자(`variant`, `status`, `tone`) 추가. QSS 안의 B·C 대응을 적용했다.
  - 표와 다르게 한 곳: SpinBox 화살표 hover는 표의 surface.raised가 평소 바탕과 같아 hover가 안 보이므로 surface.border(`#333333`)로 했다.
  - 표에 없던 역할 맞춤: 입력칸 focus 바탕·일반 탭 선택 바탕 `#262626` → surface.raised, 그래프 이전·다음 비활성 바탕 `#2a2a2a` → surface.disabled.
  - 그대로 둔 어긋남: 초록 제목(`dialog_green_box`, `dialog_step_cap`)이 run 버튼 바탕색을 글자로 쓴다. 3단계에서 정한다.
- 3단계(2026-12-02 완료): `main_ui.py`, `ui/*.py`에 hex·색 이름 0개 (`scratch/ui_color_scan.py` 기준 QSS 포함 0). 흔한 꼴은 일회용 변환(사용자 승인, 스크립트는 스크래치패드에서 쓰고 버림) 후 diff를 읽어 고쳤고, 나머지는 손으로 고쳤다.
  - 버튼 색이 원래 variant 색이면 그 variant를 그대로 썼다(화면 변화 없음). variant 색이 아니었던 버튼만 하는 일로 골랐다:
    - `btn_exp_auto` `#448aff` → primary (슬라이드의 첫 동작), `btn_how_to_move` `#448aff` → move (안내 창 열기)
    - `btn_step2_zero_pose` `#34495e` → move, `btn_joint_clear`·`btn_step2_clear` `#34495e` → neutral
    - `btn_reconnect_cam` `#00838f` → move (C-5), 마커 모니터 ON → save (C-5), OFF → move (예전에는 한 번 끄면 기본 버튼색)
  - 이름과 색 역할이 어긋났던 곳은 하는 일로 바꿈 (사용자 "바꿔줘", 2026-12-02): `btn_start_wizard` apply → primary(빈 화면의 첫 동작), `btn_joint_apply` run → apply(`setting.yaml`에 기록), `btn_apply_new_offset` run → apply(로봇 홈에 기록), `dialog_green_box` 제목 → tone.section(그룹 제목), `dialog_step_cap` → tone.headline(위자드 그림 설명과 같게).
  - 동작으로 달라지는 것: 역할 버튼에 hover·pressed 색이 생김(인라인 바탕색이 막고 있었음). 비활성 버튼은 모두 같은 회색(연결 중·계산 중 포함). 인트린식 상태 "N장 더 필요" 글자 `#b0bec5` → status.idle.
  - 역할 대신 `color()` 토큰을 쓴 곳: 체크박스 글자(역할 선택자는 QLabel만), `HowToMoveArmsDialog`·`RobotIpDialog` 안(자기 일반 규칙이 역할 선택자를 이김), 상태 원 그림, 영상 칸, 그룹 제목.
