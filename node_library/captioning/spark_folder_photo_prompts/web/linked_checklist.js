import { app } from "../../scripts/app.js";
const { LiteGraph } = window;

function projectLink(url) {
    try {
        const parsed = new URL(url);
        return ["http:", "https:"].includes(parsed.protocol) ? parsed.href : null;
    } catch {
        return null;
    }
}

class LinkedChecklist extends LiteGraph.LGraphNode {
    static title = "Linked Checklist";

    constructor(title) {
        super(title);
        this.isVirtualNode = true;
        this.properties.entries = [];
        this.properties.description = "";
        this.color = "#785d25";
        this.bgcolor = "#41320f";

        this.content = document.createElement("section");
        this.content.className = "comfy-linked-checklist";
        Object.assign(this.content.style, {
            padding: "10px 16px",
            minWidth: "0",
            color: "var(--input-text, #f1f1f1)",
            fontSize: "15px",
            overflow: "auto",
            boxSizing: "border-box",
        });
        this.content.dataset.captureWheel = "true";
        this.content.addEventListener("keydown", event => event.stopPropagation());
        this.addDOMWidget("checklist", "linked-checklist", this.content, {
            serialize: false,
            getMinHeight: () => 235,
        });
        this.size = [440, 300];
    }

    onConfigure() {
        this.renderChecklist();
    }

    renderChecklist() {
        const list = document.createElement("ul");
        Object.assign(list.style, {
            display: "grid",
            gap: "5px",
            listStyle: "none",
            margin: "0",
            padding: "0",
        });
        const entries = this.properties.entries;
        if (Array.isArray(entries)) {
            entries.forEach((entry, index) => {
                if (typeof entry?.name !== "string") return;
                const row = document.createElement("li");
                Object.assign(row.style, {
                    display: "flex",
                    alignItems: "center",
                    gap: "10px",
                    minHeight: "24px",
                });

                const checkbox = document.createElement("input");
                checkbox.type = "checkbox";
                checkbox.checked = entry.checked === true;
                checkbox.setAttribute("aria-label", `Mark ${entry.name} as implemented`);
                Object.assign(checkbox.style, {
                    appearance: "auto",
                    width: "17px",
                    height: "17px",
                    flexShrink: "0",
                    cursor: "pointer",
                    margin: "0",
                    accentColor: "#78bd95",
                });
                checkbox.addEventListener("change", () => {
                    const currentEntries = this.properties.entries;
                    if (currentEntries[index].checked === checkbox.checked) return;
                    this.graph?.beforeChange();
                    this.properties.entries = currentEntries.map((item, itemIndex) =>
                        itemIndex === index ? { ...item, checked: checkbox.checked } : item
                    );
                    this.graph?.afterChange();
                });

                const url = projectLink(entry.url);
                const name = document.createElement(url ? "a" : "span");
                name.textContent = entry.name;
                if (url) {
                    name.href = url;
                    name.target = "_blank";
                    name.rel = "noopener noreferrer";
                    name.style.color = "var(--link-color, #8ad3ff)";
                    name.style.textDecoration = "underline";
                }
                row.append(checkbox, name);
                list.append(row);
            });
        }

        this.content.replaceChildren(list);
        if (this.properties.description) {
            const description = document.createElement("p");
            description.textContent = this.properties.description;
            description.style.margin = "12px 0 0";
            description.style.lineHeight = "1.45";
            this.content.append(description);
        }
    }
}

app.registerExtension({
    name: "Local.LinkedChecklist",
    registerCustomNodes() {
        LiteGraph.registerNodeType("LinkedChecklist", LinkedChecklist);
        LinkedChecklist.category = "utilities";
    },
});
