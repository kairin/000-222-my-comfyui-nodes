# How Vision Lab starts in Colab

[Open Vision Lab in Colab](https://colab.research.google.com/github/kairin/000-222-my-comfyui-nodes/blob/20261231-054037-colab-pinned-bootstrap/notebooks/Vision_Lab.ipynb) and choose **Runtime → Run all**. Allow Google access when prompted. Keep step 9 running while you use the app.

```mermaid
flowchart TD
    Start(["Vision Lab in Colab · Run all"]) --> Check{"Step 0 · Check GitHub Releases"}
    Check -->|Stable release found| Stable["Highest numbered release-v-X.Y.Z"]
    Check -->|None published| Review["Identify the review build"]
    Check -->|Lookup failed| Stop["Stop and show the cause"]
    Stable --> Pin["Pin one commit for this run"]
    Review --> Pin
    Pin --> Verify{"Does the open notebook match?"}
    Verify -->|No| Update["Open the matching version and run again"]
    Verify -->|Yes| GPU["Step 1 · Check GPU and access to both secrets"]
    GPU --> Drive["Steps 2–3 · Mount Drive and find libraries"]
    Drive --> Token["Step 4 · Read HF_TOKEN for downloads"]
    Token --> App["Steps 5–6 · Verify app files with SHA-256 and prepare packages"]
    App --> Models["Steps 7–8 · Check space, download and verify models"]
    Models --> Login["Step 9 · Use QWEN_APP_PASSWORD for Gradio login"]
    Login --> Open(["Open Vision Lab · Sign in as qwen"])
    Open --> Save["Drive · Save outputs and photo history"]
    classDef action fill:#963816,stroke:#963816,color:#ffffff
    classDef blocked fill:#fff1ef,stroke:#b94331,color:#722414
    class Start,Open action
    class Stop,Update blocked
```

The diagram shows the direct launcher. Every required check stops on failure. A successful search with no stable release is the only case that uses the labeled review build. A GitHub outage or an invalid response stops startup.

## What happens after a release

**Run all** checks again on each launch. For example, `release-v-1.0.10` takes precedence over `release-v-1.0.9`. Drafts, prereleases and unpublished tags are excluded. An active session keeps its original commit. If a release changes the notebook or the app hashes, the old copy stops before opening Drive and links to the matching notebook.

## What Colab needs

- The launcher requests an A100. An L4 also supports the default offload setting. A missing or undersized GPU stops the direct launcher before model downloads.
- In Colab Secrets, grant this notebook access to `HF_TOKEN` and `QWEN_APP_PASSWORD`. Step 1 checks availability without printing values. Step 4 uses the token for downloads. Step 9 passes the password to the Gradio process.
- New files go under `MyDrive/ComfyUI/`. If a configured library is missing, the launcher can read one matching top-level folder for each input. Ambiguous matches stop the run. See [Drive storage](colab.md#folder-map).

The Gradio link is temporary and reachable from the internet. Keep it private. Stop step 9 and use **Runtime → Disconnect and delete runtime** when finished to end GPU charges.
