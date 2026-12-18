/* atoto control-plane dashboard (vanilla JS, no bundler). */
(function () {
  "use strict";

  var clientId = "ui-" + Math.random().toString(36).slice(2, 10);
  var overrideActive = false;
  var frameVersion = null;
  var frameUrl = null;
  var topologyLoaded = false;
  var activeTab = "overview";
  var liveTimer = null;
  var pumpTimer = null;

  var topo = { view: null, base: null };

  function $(id) {
    return document.getElementById(id);
  }

  function setText(id, text) {
    var node = $(id);
    if (node) {
      node.textContent = text;
    }
  }

  function fmt(value, digits) {
    var number = Number(value);
    if (!isFinite(number)) {
      return "-";
    }
    return number.toFixed(digits === undefined ? 1 : digits);
  }

  function post(action, params) {
    return fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: action, params: params || {} }),
    })
      .then(function (res) {
        return res.json().catch(function () {
          return { ok: false };
        });
      })
      .catch(function () {
        return { ok: false, code: "network" };
      });
  }

  function getJson(path) {
    return fetch(path, { cache: "no-store" }).then(function (res) {
      if (!res.ok) {
        throw new Error("http " + res.status);
      }
      return res.json();
    });
  }

  /* ---------------------------------------------------------------- tabs */
  function selectTab(name) {
    activeTab = name;
    var tabs = document.querySelectorAll(".tab");
    for (var i = 0; i < tabs.length; i += 1) {
      tabs[i].classList.toggle("active", tabs[i].getAttribute("data-tab") === name);
    }
    var panels = document.querySelectorAll(".panel");
    for (var j = 0; j < panels.length; j += 1) {
      panels[j].classList.toggle("active", panels[j].id === "tab-" + name);
    }
    if (name === "topology" && !topologyLoaded) {
      loadTopology();
    }
    scheduleLive();
  }

  /* ------------------------------------------------------------- override */
  function enterOverride(info) {
    if (overrideActive) {
      updateOverrideCard(info);
      return;
    }
    overrideActive = true;
    updateOverrideCard(info);
    $("override-card").classList.remove("hidden");
    setStatusDot("busy");
    if (liveTimer) {
      clearTimeout(liveTimer);
      liveTimer = null;
    }
  }

  function leaveOverride() {
    if (!overrideActive) {
      return;
    }
    overrideActive = false;
    $("override-card").classList.add("hidden");
    setStatusDot("online");
    scheduleLive();
  }

  function updateOverrideCard(info) {
    if (!info) {
      return;
    }
    setText("override-game", "game " + (info.game_type || "—"));
    setText("override-phase", "phase " + (info.phase || "—"));
    var started = "";
    if (info.started_at) {
      started = new Date(info.started_at * 1000).toLocaleTimeString();
    }
    setText("override-since", "started " + (started || "—"));
  }

  function setStatusDot(mode) {
    var dot = $("status-dot");
    if (!dot) {
      return;
    }
    dot.classList.remove("online", "busy");
    if (mode === "online") {
      dot.classList.add("online");
    } else if (mode === "busy") {
      dot.classList.add("busy");
    }
  }

  /* ---------------------------------------------------------- state poll */
  function renderState(data) {
    if (!data || !data.ok) {
      return;
    }
    var capture = data.capture || {};
    var player = data.player || {};
    var map = data.map || {};
    var combat = data.combat || {};
    var status = data.status_bar || {};
    var override = data.override || {};

    if (override.active) {
      enterOverride(override);
    } else if (overrideActive) {
      leaveOverride();
    }

    setStatusDot(capture.stalled ? "busy" : "online");
    setText("map-name", map.id ? map.id + " · " + (map.name || "") : "未绑定地图");
    setText("fps-chip", "capture " + fmt(capture.fps, 1) + " FPS");

    var metrics = [
      ["位置 X", fmt(player.wx, 1)],
      ["位置 Y", fmt(player.wy, 1)],
      ["平台", player.platform_id === null || player.platform_id === undefined ? "-" : player.platform_id],
      ["状态", combat.state || "-"],
      ["采集", fmt(capture.fps, 1) + " FPS"],
      ["视觉", fmt((data.vision || {}).fps, 1) + " FPS"],
      ["帧数", capture.frame_version || ((data.web || {}).frame_version || 0)],
      ["延迟补偿", fmt((data.physics || {}).obs_lag_sec, 3) + " s"],
    ];
    var box = $("metrics");
    if (box) {
      box.innerHTML = "";
      metrics.forEach(function (item) {
        var div = document.createElement("div");
        div.className = "metric";
        var label = document.createElement("label");
        label.textContent = item[0];
        var value = document.createElement("span");
        value.textContent = String(item[1]);
        div.appendChild(label);
        div.appendChild(value);
        box.appendChild(div);
      });
    }

    var hp = Number(status.hp_pct || 0) * 100;
    var mp = Number(status.mp_pct || 0) * 100;
    var exp = Number(status.exp_pct || 0) * 100;
    if ($("bar-hp")) {
      $("bar-hp").style.width = Math.max(0, Math.min(100, hp)) + "%";
      $("bar-mp").style.width = Math.max(0, Math.min(100, mp)) + "%";
      $("bar-exp").style.width = Math.max(0, Math.min(100, exp)) + "%";
      setText("val-hp", status.hp_max ? status.hp + "/" + status.hp_max : fmt(hp, 0) + "%");
      setText("val-mp", status.mp_max ? status.mp + "/" + status.mp_max : fmt(mp, 0) + "%");
      setText("val-exp", fmt(exp, 1) + "%");
      setText("exp-rate", "EXP/h " + fmt(status.exp_per_hour, 0) + " · EXP/min " + fmt(status.exp_per_min, 0));
    }

    setText(
      "combat-hint",
      "敌人 " + ((data.mobs || []).length) + " · 巡逻轮次 " + (combat.sweep_cycles || 0) + " · 意图 " + ((combat.intent || {}).reason || "-")
    );
    setText("vision-hint", "后端 " + ((data.vision || {}).backend || "-") + " · 关键帧 " + ((data.vision || {}).keyframes || 0));
    setText(
      "physics-hint",
      "walk " + fmt((data.physics || {}).walk_speed_px, 1) + " px/s · jump " + fmt((data.physics || {}).jump_height, 1) + " px"
    );
  }

  function pollState() {
    getJson("/api/state")
      .then(function (data) {
        renderState(data);
      })
      .catch(function () {
        setStatusDot("offline");
      });
  }

  function pollLogs() {
    if (overrideActive) {
      return;
    }
    getJson("/api/logs?limit=200")
      .then(function (data) {
        if (overrideActive || !data || !data.logs) {
          return;
        }
        var lines = data.logs.map(function (entry) {
          return "[" + entry.level + "] " + entry.message;
        });
        var node = $("log-list");
        if (node) {
          node.textContent = lines.join("\n");
          node.scrollTop = node.scrollHeight;
        }
      })
      .catch(function () {});
  }

  /* ----------------------------------------------------------- frame poll */
  function showFrameEmpty(text) {
    var empty = $("frame-empty");
    if (empty) {
      empty.textContent = text;
      empty.style.display = "block";
    }
    var img = $("live-frame");
    if (img) {
      img.style.display = "none";
    }
  }

  function pumpFrame() {
    if (overrideActive) {
      pumpTimer = setTimeout(pumpFrame, 600);
      return;
    }
    var url = "/api/frame?client=" + encodeURIComponent(clientId);
    if (frameVersion !== null) {
      url += "&since=" + encodeURIComponent(frameVersion);
    }
    fetch(url, { cache: "no-store" })
      .then(function (res) {
        if (overrideActive) {
          return null;
        }
        if (res.status === 204) {
          if (res.headers.get("X-Override-Active") === "1") {
            enterOverride({});
          }
          return null;
        }
        if (res.status === 503) {
          showFrameEmpty("等待共享内存帧…");
          return null;
        }
        if (res.status !== 200) {
          return null;
        }
        var version = res.headers.get("X-Frame-Version");
        return res.blob().then(function (blob) {
          if (overrideActive) {
            return null;
          }
          if (frameUrl) {
            URL.revokeObjectURL(frameUrl);
          }
          frameUrl = URL.createObjectURL(blob);
          var img = $("live-frame");
          if (img) {
            img.src = frameUrl;
            img.style.display = "block";
          }
          var empty = $("frame-empty");
          if (empty) {
            empty.style.display = "none";
          }
          frameVersion = version;
          setText("frame-meta", "frame #" + version);
          return null;
        });
      })
      .catch(function () {
        showFrameEmpty("控制面连接中断…");
      })
      .then(function () {
        pumpTimer = setTimeout(pumpFrame, 110);
      });
  }

  function pumpMinimap() {
    if (overrideActive || activeTab !== "topology") {
      return;
    }
    var url = "/api/minimap_frame?client=" + encodeURIComponent(clientId + "-mm");
    fetch(url, { cache: "no-store" })
      .then(function (res) {
        if (overrideActive || res.status !== 200) {
          return null;
        }
        return res.blob().then(function (blob) {
          if (overrideActive) {
            return null;
          }
          var img = $("minimap-frame");
          if (img) {
            img.src = URL.createObjectURL(blob);
          }
          return null;
        });
      })
      .catch(function () {});
  }

  /* ------------------------------------------------------------ topology */
  function loadTopology() {
    getJson("/api/topology")
      .then(function (data) {
        if (!data || !data.ok) {
          return;
        }
        topologyLoaded = true;
        renderTopology(data);
      })
      .catch(function () {});
  }

  function worldBounds(data) {
    var minX = Infinity;
    var minY = Infinity;
    var maxX = -Infinity;
    var maxY = -Infinity;
    (data.platforms || []).forEach(function (platform) {
      minX = Math.min(minX, platform.x1, platform.x2);
      maxX = Math.max(maxX, platform.x1, platform.x2);
      minY = Math.min(minY, platform.y1, platform.y2);
      maxY = Math.max(maxY, platform.y1, platform.y2);
    });
    (data.portals || []).forEach(function (portal) {
      minX = Math.min(minX, portal.x);
      maxX = Math.max(maxX, portal.x);
      minY = Math.min(minY, portal.y);
      maxY = Math.max(maxY, portal.y);
    });
    if (!isFinite(minX) || !isFinite(minY)) {
      return { x: 0, y: 0, w: 1200, h: 600 };
    }
    var pad = 60;
    return { x: minX - pad, y: minY - pad, w: Math.max(80, maxX - minX + pad * 2), h: Math.max(80, maxY - minY + pad * 2) };
  }

  function svgEl(name, attrs) {
    var node = document.createElementNS("http://www.w3.org/2000/svg", name);
    Object.keys(attrs || {}).forEach(function (key) {
      node.setAttribute(key, attrs[key]);
    });
    return node;
  }

  function renderTopology(data) {
    var svg = $("topo");
    if (!svg) {
      return;
    }
    while (svg.firstChild) {
      svg.removeChild(svg.firstChild);
    }
    var bounds = worldBounds(data);
    topo.base = bounds;
    topo.view = { x: bounds.x, y: bounds.y, w: bounds.w, h: bounds.h };
    applyView();

    var edges = svgEl("g", { id: "topo-edges" });
    var platforms = svgEl("g", { id: "topo-platforms" });
    var nodes = svgEl("g", { id: "topo-nodes" });
    var playerLayer = svgEl("g", { id: "topo-player-layer" });
    svg.appendChild(edges);
    svg.appendChild(platforms);
    svg.appendChild(nodes);
    svg.appendChild(playerLayer);

    (data.edges || []).forEach(function (edge) {
      var src = null;
      var dst = null;
      (data.platforms || []).forEach(function (platform) {
        if (platform.id === edge.src) {
          src = platform;
        }
        if (platform.id === edge.dst) {
          dst = platform;
        }
      });
      if (!src || !dst) {
        return;
      }
      var color = edge.kind === "CLIMB" ? "#ffb84d" : edge.kind.indexOf("TELEPORT") === 0 ? "#b18cff" : edge.kind === "PORTAL" ? "#4aa3ff" : edge.kind.indexOf("JUMP") === 0 ? "#35d0a0" : "#3a4d66";
      var line = svgEl("line", {
        x1: edge.takeoff_x,
        y1: src.y1,
        x2: edge.landing_x,
        y2: dst.y1,
        stroke: color,
        "stroke-width": Math.max(1, topo.view.w / 900),
        "stroke-dasharray": edge.kind === "WALK" ? "0" : "6 5",
        opacity: "0.65",
      });
      edges.appendChild(line);
    });

    (data.platforms || []).forEach(function (platform) {
      var segments = platform.segments && platform.segments.length ? platform.segments : [[platform.x1, platform.y1, platform.x2, platform.y2]];
      segments.forEach(function (segment) {
        var line = svgEl("line", {
          x1: segment[0],
          y1: segment[1],
          x2: segment[2],
          y2: segment[3],
          stroke: platform.narrow ? "#ffb84d" : "#cbd5e1",
          "stroke-width": Math.max(2, topo.view.w / 480),
          "stroke-linecap": "round",
        });
        platforms.appendChild(line);
      });
      var label = svgEl("text", {
        x: platform.id === undefined ? platform.x1 : (platform.x1 + platform.x2) / 2,
        y: ((platform.y1 + platform.y2) / 2) - 8,
        fill: "#64748b",
        "font-size": Math.max(8, topo.view.w / 90),
        "text-anchor": "middle",
      });
      label.textContent = "P" + platform.id;
      platforms.appendChild(label);
    });

    (data.ropes || []).forEach(function (rope) {
      platforms.appendChild(
        svgEl("line", {
          x1: rope.x,
          y1: rope.y1,
          x2: rope.x,
          y2: rope.y2,
          stroke: "#ffb84d",
          "stroke-width": Math.max(1.5, topo.view.w / 700),
        })
      );
    });

    (data.portals || []).forEach(function (portal) {
      nodes.appendChild(
        svgEl("circle", { cx: portal.x, cy: portal.y, r: Math.max(4, topo.view.w / 220), fill: "#4aa3ff", opacity: "0.85" })
      );
    });

    (data.mobs || []).forEach(function (mob) {
      nodes.appendChild(
        svgEl("circle", { cx: mob.x, cy: mob.y, r: Math.max(3, topo.view.w / 300), fill: "#ff5f6d", opacity: "0.7" })
      );
    });

    var you = svgEl("circle", { id: "topo-you", cx: 0, cy: 0, r: Math.max(5, topo.view.w / 180), fill: "#35d0a0", stroke: "#0d1117", "stroke-width": "2" });
    playerLayer.appendChild(you);
    var youLabel = svgEl("text", { id: "topo-you-label", x: 0, y: 0, fill: "#35d0a0", "font-size": Math.max(10, topo.view.w / 80) });
    youLabel.textContent = "YOU";
    playerLayer.appendChild(youLabel);

    setText("topo-player", "YOU —");
    setText("topo-state", "state —");
    setText("topo-route", "route —");
    setText("topo-sweep", "sweep —");
  }

  function applyView() {
    var svg = $("topo");
    if (!svg || !topo.view) {
      return;
    }
    svg.setAttribute("viewBox", [topo.view.x, topo.view.y, topo.view.w, topo.view.h].join(" "));
  }

  function livePump() {
    if (liveTimer) {
      clearTimeout(liveTimer);
      liveTimer = null;
    }
    if (overrideActive || activeTab !== "topology") {
      liveTimer = setTimeout(livePump, 500);
      return;
    }
    getJson("/api/topology/live")
      .then(function (data) {
        if (overrideActive || !data || !data.ok) {
          return;
        }
        var you = $("topo-you");
        var label = $("topo-you-label");
        if (you) {
          you.setAttribute("cx", data.wx);
          you.setAttribute("cy", data.wy);
        }
        if (label) {
          label.setAttribute("x", data.wx + 8);
          label.setAttribute("y", data.wy - 8);
        }
        setText("topo-player", "YOU " + fmt(data.wx, 1) + ", " + fmt(data.wy, 1));
        setText("topo-state", "state " + (data.state || "-") + " / " + (data.combat || "-"));
        setText("topo-route", "platform " + (data.platform_id === null ? "-" : data.platform_id) + " · fps " + fmt(data.fps, 1));
        setText("topo-sweep", "sweep " + (data.sweep_index || 0) + " · vx " + fmt(data.vx, 1));
        if (data.override_active) {
          enterOverride({});
        }
      })
      .catch(function () {})
      .then(function () {
        liveTimer = setTimeout(livePump, 100);
      });
  }

  function scheduleLive() {
    if (activeTab === "topology") {
      livePump();
      pumpMinimap();
    }
  }

  /* ------------------------------------------------------ topology zoom */
  function bindTopologyInteractions() {
    var svg = $("topo");
    if (!svg) {
      return;
    }
    var drag = null;
    svg.addEventListener("wheel", function (event) {
      if (!topo.view) {
        return;
      }
      event.preventDefault();
      var rect = svg.getBoundingClientRect();
      var fx = (event.clientX - rect.left) / rect.width;
      var fy = (event.clientY - rect.top) / rect.height;
      var scale = event.deltaY > 0 ? 1.12 : 0.89;
      var view = topo.view;
      var newW = Math.min(Math.max(view.w * scale, 120), (topo.base ? topo.base.w : 4000) * 3);
      var newH = newW * (view.h / view.w);
      var cx = view.x + view.w * fx;
      var cy = view.y + view.h * fy;
      topo.view = { x: cx - newW * fx, y: cy - newH * fy, w: newW, h: newH };
      applyView();
    }, { passive: false });

    svg.addEventListener("mousedown", function (event) {
      if (!topo.view) {
        return;
      }
      drag = { x: event.clientX, y: event.clientY, view: Object.assign({}, topo.view) };
      svg.classList.add("dragging");
    });
    window.addEventListener("mousemove", function (event) {
      if (!drag || !topo.view) {
        return;
      }
      var rect = svg.getBoundingClientRect();
      var dx = ((event.clientX - drag.x) / Math.max(rect.width, 1)) * drag.view.w;
      var dy = ((event.clientY - drag.y) / Math.max(rect.height, 1)) * drag.view.h;
      topo.view = { x: drag.view.x - dx, y: drag.view.y - dy, w: drag.view.w, h: drag.view.h };
      applyView();
    });
    window.addEventListener("mouseup", function () {
      drag = null;
      svg.classList.remove("dragging");
    });
  }

  /* -------------------------------------------------------- skill preview */
  function drawSkillPreview() {
    var svg = $("skill-preview");
    if (!svg) {
      return;
    }
    while (svg.firstChild) {
      svg.removeChild(svg.firstChild);
    }
    var reach = Number($("skill-reach").value || 95);
    var behind = Number($("skill-behind").value || 20);
    var aoe = $("skill-aoe").checked;
    svg.appendChild(svgEl("line", { x1: -200, y1: 0, x2: 200, y2: 0, stroke: "#253143", "stroke-width": 1 }));
    svg.appendChild(svgEl("line", { x1: 0, y1: -100, x2: 0, y2: 100, stroke: "#253143", "stroke-width": 1 }));
    var rect = svgEl("rect", {
      x: -behind,
      y: -60,
      width: reach + behind,
      height: 100,
      fill: aoe ? "rgba(53,208,160,0.18)" : "rgba(74,163,255,0.16)",
      stroke: aoe ? "#35d0a0" : "#4aa3ff",
      "stroke-width": 1.5,
    });
    svg.appendChild(rect);
    var dot = svgEl("circle", { cx: 0, cy: 0, r: 5, fill: "#35d0a0" });
    svg.appendChild(dot);
  }

  /* --------------------------------------------------------------- wiring */
  function bind() {
    var tabs = document.querySelectorAll(".tab");
    for (var i = 0; i < tabs.length; i += 1) {
      tabs[i].addEventListener("click", function (event) {
        selectTab(event.currentTarget.getAttribute("data-tab"));
      });
    }

    $("btn-combat").addEventListener("click", function () {
      post("set_combat", { enabled: !(window.__combatEnabled !== false) }).then(function (result) {
        if (result && result.ok) {
          window.__combatEnabled = result.enabled;
          setText("combat-hint", "挂机 " + (result.enabled ? "开启" : "关闭"));
        }
      });
    });

    $("btn-release").addEventListener("click", function () {
      post("release_all", {}).then(function (result) {
        setText("combat-hint", result && result.ok ? "已全部松开" : "松开失败");
      });
    });

    $("btn-stop-nav").addEventListener("click", function () {
      post("stop_navigation", {}).then(function (result) {
        setText("combat-hint", result && result.ok ? "导航已停止" : "停止失败");
      });
    });

    $("select-mode").addEventListener("change", function (event) {
      post("set_mode", { mode: event.target.value });
    });

    $("btn-patrol").addEventListener("click", function () {
      var raw = $("input-patrol").value || "";
      var platforms = raw
        .split(",")
        .map(function (part) {
          return Number(part.trim());
        })
        .filter(function (value) {
          return isFinite(value);
        });
      var sweeps = Number($("input-sweeps").value || 0);
      post("set_patrol", { platforms: platforms, sweeps: sweeps }).then(function (result) {
        setText("combat-hint", result && result.ok ? "巡逻已应用: " + platforms.join(",") : "巡逻应用失败");
      });
    });

    $("btn-vision").addEventListener("click", function () {
      post("set_vision", {
        conf: Number($("input-conf").value),
        stride: Number($("input-stride").value),
        target_fps: Number($("input-target-fps").value),
        show_box_labels: $("input-labels").checked,
      }).then(function (result) {
        setText("vision-hint", result && result.ok ? "视觉参数已更新" : "更新失败");
      });
    });

    $("input-conf").addEventListener("input", function (event) {
      setText("val-conf", Number(event.target.value).toFixed(2));
    });

    $("btn-physics").addEventListener("click", function () {
      post("set_physics", {
        speed_pct: Number($("input-speed").value),
        teleport_dist_x: Number($("input-tp").value),
      }).then(function (result) {
        setText("physics-hint", result && result.ok ? "物理参数已更新" : "更新失败");
      });
    });

    $("btn-skill").addEventListener("click", function () {
      post("set_skill", {
        skill: {
          name: $("skill-name").value || "basic",
          key: $("skill-key").value || "attack",
          aoe: $("skill-aoe").checked,
          reach_x: Number($("skill-reach").value || 95),
          behind_x: Number($("skill-behind").value || 20),
          cast_lock_ms: Number($("skill-lock").value || 180),
        },
      }).then(function (result) {
        setText("skill-hint", result && result.ok ? "技能已保存" : "保存失败");
        drawSkillPreview();
      });
    });

    $("btn-key").addEventListener("click", function () {
      post("key_test", {
        key: $("input-key").value || "jump",
        hold_ms: Number($("input-key-ms").value || 60),
      }).then(function (result) {
        setText("key-hint", result && result.ok ? "已发送 " + result.tapped : "发送失败");
      });
    });

    ["skill-reach", "skill-behind", "skill-aoe"].forEach(function (id) {
      var node = $(id);
      if (node) {
        node.addEventListener("input", drawSkillPreview);
        node.addEventListener("change", drawSkillPreview);
      }
    });

    bindTopologyInteractions();
    drawSkillPreview();
  }

  function boot() {
    bind();
    pollState();
    pollLogs();
    pumpFrame();
    setInterval(pollState, 1000);
    setInterval(pollLogs, 3000);
    setInterval(function () {
      if (activeTab === "topology" && !overrideActive) {
        pumpMinimap();
      }
    }, 500);
    liveTimer = setTimeout(livePump, 500);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
