# HRQA UML Diagrams

This document provides UML-style diagrams for the HRQA repository using Mermaid notation.

## 1. High-Level Component Diagram

```mermaid
flowchart TD
  API[FastAPI App<br/>`src/api/main.py`]
  ORC[AgentOrchestrator<br/>`src/agent/orchestrator.py`]
  PLNR[TaskPlanner<br/>`src/agent/planner.py`]
  EXEC[ToolExecutor<br/>`src/agent/executor.py`]
  RAG[RAGPipeline<br/>`src/rag/rag_pipeline.py`]
  CLIENT[MCPClient<br/>`src/mcp_server/fastmcp_client.py`]
  SERVER[FastMCP Server<br/>`src/mcp_server/app.py`]
  TOOLS[HRTools + MockDataStore<br/>`src/mcp_server/tools.py`]
  STORE[VectorStore<br/>`src/rag/vector_store.py`]
  POLICIES[Policy Documents<br/>`policies/`]

  API --> ORC
  ORC --> PLNR
  ORC --> RAG
  ORC --> EXEC
  EXEC --> CLIENT
  CLIENT --> SERVER
  SERVER --> TOOLS
  RAG --> STORE
  STORE --> POLICIES

  subgraph RAG Components
    DL[DocumentLoader<br/>`src/rag/document_loader.py`]
    CH[DocumentChunker<br/>`src/rag/chunker.py`]
    EMB[Embedder<br/>`src/rag/embedder.py`]
    RET[Retriever<br/>`src/rag/retriever.py`]
    GEN[Generator<br/>`src/rag/generator.py`]
  end

  RAG --> DL
  RAG --> CH
  RAG --> EMB
  RAG --> RET
  RAG --> GEN
```

## 2. Class Diagram

```mermaid
classDiagram
  class AgentOrchestrator {
    +RAGPipeline rag_pipeline
    +ToolExecutor executor
    +TaskPlanner planner
    +OpenAI client
    +_resolve_employee_from_query(query)
    +_query_likely_targets_a_person(query)
    +run_agent_loop(...) 
  }

  class ToolExecutor {
    +MCPClient mcp_client
    +load_openai_tools(refresh)
    +call_one(tool_name, arguments)
    +call_many(calls)
    +parse_tool_calls(message)
  }

  class TaskPlanner {
    +OpenAI client
    +should_use_rag_only(query, employee_id)
    +requires_employee_context(query, employee_id)
  }

  class RAGPipeline {
    +DocumentLoader document_loader
    +DocumentChunker chunker
    +Embedder embedder
    +VectorStore vector_store
    +Retriever retriever
    +Generator generator
    +index_documents(force_rebuild)
    +query(question, ...)
  }

  class Generator {
    +generate(query, context, conversation_history)
    +generate_with_guardrails(query, context, conversation_history)
  }

  class Retriever {
    +retrieve(query, k, filters, rerank)
    +retrieve_for_policy_query(query, document_types)
  }

  class VectorStore {
    +add_chunks(chunks)
    +search(query, k, filter_metadata)
    +save()
    +clear()
  }

  class FastAPIApp {
    +ChatRequest
    +ChatResponse
    +health()
    +chat()
    +initialize_heavy_components()
  }

  class MCPClient {
    +list_tools()
    +call_tool(name, arguments)
    +health_check()
  }

  class FastMCPServer {
    +lookup_employee_profile(...)
    +check_pto_balance(...)
    +lookup_benefits_status(...)
    +create_mock_hr_ticket(...)
    +draft_hr_email(...)
    +check_policy_compliance(...)
    +search_policy_documents(...)
    +get_policy_section(...)
  }

  AgentOrchestrator --> RAGPipeline
  AgentOrchestrator --> ToolExecutor
  AgentOrchestrator --> TaskPlanner
  ToolExecutor --> MCPClient
  RAGPipeline --> Generator
  RAGPipeline --> Retriever
  RAGPipeline --> VectorStore
  FastAPIApp --> AgentOrchestrator
  MCPClient --> FastMCPServer
  FastMCPServer --> TOOLS
  TOOLS --> MockDataStore
```

## 3. Sequence Diagram: Chat Request Flow

```mermaid
sequenceDiagram
  participant User
  participant API as FastAPI
  participant Orchestrator as AgentOrchestrator
  participant Planner as TaskPlanner
  participant RAG as RAGPipeline
  participant Executor as ToolExecutor
  participant Client as MCPClient
  participant Server as FastMCP
  participant HR as HRTools
  participant Data as MockDataStore
  participant LLM as OpenAI

  User->>API: POST /chat
  API->>Orchestrator: handle_question(message, employee_id)
  Orchestrator->>Planner: should_use_rag_only(query)
  Orchestrator->>RAG: query(query)
  RAG-->>Orchestrator: policy chunks
  Orchestrator->>Executor: load_openai_tools()
  Orchestrator->>LLM: create chat completion with tool schema

  alt LLM issues tool call
    LLM-->>Orchestrator: tool_calls
    Orchestrator->>Executor: parse_tool_calls(message)
    Executor->>Client: call_tool(name, args)
    Client->>Server: HTTP /tools/call
    Server->>HR: execute tool
    HR->>Data: read mock_data
    Data-->>HR: employee/pto/benefits data
    HR-->>Server: tool result
    Server-->>Client: result
    Client-->>Executor: invocation result
    Executor-->>Orchestrator: tool invocation
    Orchestrator->>LLM: chat completion with tool results
  end

  Orchestrator-->>API: final answer + citations + trace
  API-->>User: response
```

## Notes

- The diagrams reflect the current HRQA architecture as implemented in `src/`.
- The MCP server runs as a separate process and exposes HR tools from `src/mcp_server/tools.py`.
- The RAG pipeline uses `policies/` as the source documents and persists embeddings into `data/vector_store`.
