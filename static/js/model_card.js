document.addEventListener("DOMContentLoaded", () => {
    const bundle = window.MODEL_CARD_BUNDLE;
    const models = bundle.models;
    const modelKeys = Object.keys(models);

    let activeKey = modelKeys[0];

    const COLORS = {
        logistic_regression: "#38bdf8",
        random_forest: "#10b981",
        gradient_boosting: "#f59e0b",
        rbf_svm: "#a78bfa",
    };

    const thresholdSlider = document.getElementById("threshold-slider");
    const thresholdDisplay = document.getElementById("threshold-display");

    function renderModelCard(key) {
        activeKey = key;
        const card = models[key];

        // Update active tab & table highlight
        document.querySelectorAll(".tab-btn").forEach((btn) => {
            btn.classList.toggle("active", btn.getAttribute("data-model") === key);
        });
        document.querySelectorAll(".benchmark-table tbody tr").forEach((tr) => {
            tr.classList.toggle("selected-row", tr.getAttribute("data-row-model") === key);
        });

        // Governance header
        document.getElementById("card-model-name").textContent = card.name;
        document.getElementById("card-model-family").textContent = card.family;
        document.getElementById("card-model-version").textContent = card.version;

        const hpStr = Object.entries(card.hyperparameters)
            .map(([k, v]) => `${k}=${v}`)
            .join(" · ");
        document.getElementById("card-hyperparams").textContent = `Hyperparameters: ${hpStr}`;

        const ops = card.operational_stats;
        document.getElementById("stat-cv-auc").textContent = `${ops.cv_roc_auc_mean.toFixed(4)} ± ${ops.cv_roc_auc_std.toFixed(4)}`;
        document.getElementById("stat-train-time").textContent = `${ops.train_time_ms.toFixed(1)} ms`;
        document.getElementById("stat-infer-time").textContent = `${ops.inference_time_ms.toFixed(2)} ms`;

        document.getElementById("card-intended-use").textContent = card.model_card_sections.intended_use;
        document.getElementById("card-limitations").textContent = card.model_card_sections.limitations;
        document.getElementById("card-ethics").textContent = card.model_card_sections.ethical_considerations;

        // Feature importance bars
        const featContainer = document.getElementById("feature-bars");
        featContainer.innerHTML = "";
        const maxImp = Math.max(...card.feature_importance.map((f) => f.importance), 0.01);
        card.feature_importance.forEach((item) => {
            const pct = (item.importance / maxImp) * 100;
            const row = document.createElement("div");
            row.className = "feat-row";
            row.innerHTML = `
                <span title="${item.feature}">${item.feature}</span>
                <div class="feat-track"><div class="feat-fill" style="width: ${pct.toFixed(1)}%"></div></div>
                <strong>${(item.importance * 100).toFixed(1)}%</strong>
            `;
            featContainer.appendChild(row);
        });

        // Subgroup slice table
        const sliceBody = document.getElementById("slice-tbody");
        sliceBody.innerHTML = "";
        card.subgroup_slices.forEach((s) => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>${s.slice}</td>
                <td>${s.count}</td>
                <td>${(s.positive_rate * 100).toFixed(1)}%</td>
                <td>${s.accuracy.toFixed(4)}</td>
                <td><strong>${s.recall.toFixed(4)}</strong></td>
                <td>${s.precision.toFixed(4)}</td>
            `;
            sliceBody.appendChild(tr);
        });

        // Reset threshold to 0.50 on model switch and update metrics
        thresholdSlider.value = "0.50";
        updateThresholdMetrics(0.50);
    }

    async function updateThresholdMetrics(threshold) {
        thresholdDisplay.textContent = Number(threshold).toFixed(2);
        try {
            const res = await fetch("/api/threshold", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ model_key: activeKey, threshold: Number(threshold) }),
            });
            const data = await res.json();
            if (!res.ok) return;

            document.getElementById("kpi-acc").textContent = data.accuracy.toFixed(4);
            document.getElementById("kpi-prec").textContent = data.precision.toFixed(4);
            document.getElementById("kpi-rec").textContent = data.recall.toFixed(4);
            document.getElementById("kpi-f1").textContent = data.f1.toFixed(4);

            document.getElementById("cm-tn").textContent = data.confusion_matrix.tn;
            document.getElementById("cm-fp").textContent = data.confusion_matrix.fp;
            document.getElementById("cm-fn").textContent = data.confusion_matrix.fn;
            document.getElementById("cm-tp").textContent = data.confusion_matrix.tp;
        } catch (err) {
            console.error("Threshold API error:", err);
        }
    }

    function drawCurves() {
        drawSingleChart("roc-canvas", "roc-legend", "roc", "False Positive Rate", "True Positive Rate", true);
        drawSingleChart("pr-canvas", "pr-legend", "pr", "Recall", "Precision", false);
    }

    function drawSingleChart(canvasId, legendId, curveType, xLabel, yLabel, showDiagonal) {
        const canvas = document.getElementById(canvasId);
        const legendEl = document.getElementById(legendId);
        if (!canvas) return;

        const ctx = canvas.getContext("2d");
        const W = canvas.width;
        const H = canvas.height;
        const pad = { top: 20, right: 20, bottom: 42, left: 48 };
        const plotW = W - pad.left - pad.right;
        const plotH = H - pad.top - pad.bottom;

        ctx.clearRect(0, 0, W, H);
        const toX = (v) => pad.left + v * plotW;
        const toY = (v) => pad.top + (1 - v) * plotH;

        // Grid
        ctx.strokeStyle = "#1e293b";
        ctx.fillStyle = "#94a3b8";
        ctx.font = "11px monospace";
        for (let i = 0; i <= 10; i += 2) {
            const val = i / 10;
            const x = toX(val);
            const y = toY(val);
            ctx.beginPath();
            ctx.moveTo(x, pad.top);
            ctx.lineTo(x, pad.top + plotH);
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(pad.left, y);
            ctx.lineTo(pad.left + plotW, y);
            ctx.stroke();

            ctx.fillText(val.toFixed(1), x - 10, pad.top + plotH + 17);
            ctx.fillText(val.toFixed(1), pad.left - 30, y + 4);
        }

        ctx.fillStyle = "#cbd5e1";
        ctx.font = "12px sans-serif";
        ctx.fillText(xLabel, pad.left + plotW / 2 - 48, H - 7);

        ctx.save();
        ctx.translate(14, pad.top + plotH / 2 + 45);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText(yLabel, 0, 0);
        ctx.restore();

        if (showDiagonal) {
            ctx.save();
            ctx.strokeStyle = "#64748b";
            ctx.setLineDash([5, 5]);
            ctx.beginPath();
            ctx.moveTo(toX(0), toY(0));
            ctx.lineTo(toX(1), toY(1));
            ctx.stroke();
            ctx.restore();
        }

        legendEl.innerHTML = "";
        modelKeys.forEach((key) => {
            const card = models[key];
            const color = COLORS[key] || "#38bdf8";
            const xs = curveType === "roc" ? card.curves.roc.fpr : card.curves.pr.recall;
            const ys = curveType === "roc" ? card.curves.roc.tpr : card.curves.pr.precision;
            const aucScore = curveType === "roc" ? card.metrics_at_05.roc_auc : card.metrics_at_05.pr_auc;

            ctx.strokeStyle = color;
            ctx.lineWidth = 2.4;
            ctx.beginPath();
            xs.forEach((xVal, idx) => {
                const px = toX(xVal);
                const py = toY(ys[idx]);
                if (idx === 0) ctx.moveTo(px, py);
                else ctx.lineTo(px, py);
            });
            ctx.stroke();

            const span = document.createElement("span");
            span.className = "legend-item";
            span.innerHTML = `<span class="legend-dot" style="background:${color}"></span>${card.short_name} (${aucScore.toFixed(3)})`;
            legendEl.appendChild(span);
        });
    }

    // Event bindings
    document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => renderModelCard(btn.getAttribute("data-model")));
    });

    thresholdSlider.addEventListener("input", (e) => {
        updateThresholdMetrics(e.target.value);
    });

    document.querySelectorAll(".mini-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            const t = btn.getAttribute("data-thresh");
            thresholdSlider.value = t;
            updateThresholdMetrics(t);
        });
    });

    document.getElementById("export-card-btn").addEventListener("click", () => {
        const card = models[activeKey];
        const exportPayload = {
            dataset: bundle.dataset,
            model_card: {
                name: card.name,
                family: card.family,
                version: card.version,
                hyperparameters: card.hyperparameters,
                governance: card.model_card_sections,
                operational_stats: card.operational_stats,
                validation_metrics_at_05: card.metrics_at_05,
                top_features: card.feature_importance,
                subgroup_slice_audit: card.subgroup_slices,
            },
        };
        const blob = new Blob([JSON.stringify(exportPayload, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `model_card_${activeKey}.json`;
        a.click();
        URL.revokeObjectURL(url);
    });

    drawCurves();
    renderModelCard(activeKey);
});
