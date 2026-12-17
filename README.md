# Manindra-skills.md


# Skills & Knowledge Graph

```mermaid
flowchart TB
    CORE(["FULL-STACK AI ENGINEER"])

    %% Programming Languages
    CORE --> PROGRAMMING["Programming Languages"]
    PROGRAMMING --> PYTHON["Python"]
    PROGRAMMING --> TYPESCRIPT["TypeScript"]
    PROGRAMMING --> RUST["Rust"]

    %% Frontend Engineering
    CORE --> FRONTEND["Frontend Engineering"]
    FRONTEND --> NEXTJS["Next.js"]
    NEXTJS --> WEBAPPS["Web Application Development"]

    %% Backend Engineering
    CORE --> BACKEND["Backend Engineering"]
    BACKEND --> FASTAPI["FastAPI"]
    FASTAPI --> REST["REST API Development"]

    %% Database Engineering
    CORE --> DATABASES["Database Engineering"]
    DATABASES --> SQL["SQL Databases"]
    DATABASES --> NOSQL["NoSQL Databases"]

    %% AI and LLM Engineering
    CORE --> AI["AI & LLM Engineering"]
    AI --> LANGCHAIN["LangChain"]
    AI --> LANGGRAPH["LangGraph"]

    %% Agentic AI
    CORE --> AGENTIC["Agentic AI Systems"]
    AGENTIC --> AGENTS["AI Agents"]
    AGENTIC --> HARNESS["Agent Harness Engineering"]
    LANGCHAIN --> AGENTS
    LANGGRAPH --> AGENTS

    %% Model Engineering
    CORE --> MODELS["Model Engineering"]
    MODELS --> FINETUNING["LLM Fine-Tuning"]
    MODELS --> SLM["Building Small Language Models From Scratch"]

    %% Cloud and Deployment
    CORE --> DEPLOYMENT["Cloud & Deployment"]
    DEPLOYMENT --> RAILWAY["Railway"]
    DEPLOYMENT --> CLOUDFLARE["Cloudflare"]

    %% Relationships
    PYTHON --> FASTAPI
    TYPESCRIPT --> NEXTJS
    BACKEND --> DATABASES
    AGENTS --> HARNESS

    %% Styling
    classDef core fill:#111827,color:#ffffff,stroke:#38bdf8,stroke-width:3px
    classDef category fill:#1e293b,color:#ffffff,stroke:#64748b,stroke-width:1.5px
    classDef skill fill:#f1f5f9,color:#0f172a,stroke:#94a3b8,stroke-width:1px

    class CORE core
    class PROGRAMMING,FRONTEND,BACKEND,DATABASES,AI,AGENTIC,MODELS,DEPLOYMENT category
    class PYTHON,TYPESCRIPT,RUST,NEXTJS,WEBAPPS,FASTAPI,REST,SQL,NOSQL,LANGCHAIN,LANGGRAPH,AGENTS,HARNESS,FINETUNING,SLM,RAILWAY,CLOUDFLARE skill

    linkStyle default stroke:#64748b,stroke-width:1.5px
```
