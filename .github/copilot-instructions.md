# Copilot Instructions for Study Material Platform Backend

## Project Overview
FastAPI-based AI platform for intelligent document processing, generating quizzes, flashcards, and summaries. Built with LangGraph for persistent conversation management and ChromaDB for vector storage.

## Architecture Patterns

### Core Pattern: Singleton Service Manager
- **Location**: `app/services/service_manager.py` and `persistent_langgraph_chat_service.py`
- **Key Insight**: Chat service uses singleton pattern—initialized once on startup, persists across requests
- **Why**: Maintains expensive graph state (LangGraph object) and message history across sessions
- **Usage**: Import via `get_chat_service()` or `service_manager.get_service()`

### Document Processing Pipeline
```
Upload → File Validation → Text Extraction → Chunking → Embeddings → ChromaDB
```
- **Text Splitter**: `RecursiveCharacterTextSplitter(chunk_size=1000, overlap=200)`
- **Embeddings**: `OllamaEmbeddings` (mxbai-embed-large:335m)
- **Storage**: ChromaDB with `./data/chroma/` persistence
- **Search**: Semantic similarity search, retrieves top-k relevant chunks

### Multi-Provider LLM Factory
- **Location**: `app/services/model_factory.py`
- **Supported Providers**: Ollama, Groq, OpenAI, Google Gemini, OpenRouter
- **API Key Management**: Load from environment variables via `ModelFactory.get_api_key_for_provider()`
- **Pattern**: Config object with `provider`, `model_name`, `temperature`, `base_url` fields

## Service Layer Dependencies

### Key Service Classes

| Service | File | Purpose | Dependencies |
|---------|------|---------|--------------|
| `PersistentLangGraphChatService` | `persistent_langgraph_chat_service.py` | Conversation management (singleton) | DocumentProcessor, ModelFactory |
| `DocumentProcessor` | `document_processor.py` | File ingestion & embedding | OllamaEmbeddings, ChromaDB |
| `QuizService` | `quiz_service.py` | Quiz generation | ModelFactory |
| `FlashCardService` | `flashcard_service.py` | Flashcard generation | ModelFactory |
| `SummaryService` | `summary_service.py` | Document summarization | ModelFactory |
| `ConfigService` | `config_service.py` | Model configuration persistence | service_manager (for updates) |

### Service Initialization Pattern
```python
# Prefer using service manager for consistency
from app.services.service_manager import service_manager
quiz_service = service_manager.get_quiz_service()

# Alternative for stateless services
from app.services.quiz_service import QuizService
quiz_service = QuizService(model_config)
```

## LangChain/LangGraph Critical Fixes

### Deprecated Imports (Fixed in codebase)
- ❌ `from langchain.memory import ConversationBufferMemory` → ✅ Use simple message list instead
- ❌ `from langchain.chat_models import ChatOpenAI` → ✅ Use `langchain_openai.ChatOpenAI`
- ✅ Use `langchain_core.messages.BaseMessage, HumanMessage, AIMessage` directly
- ✅ Use `langchain_core.prompts.ChatPromptTemplate` for prompt building

### Session Management
- **Chat History**: Stored as `List[BaseMessage]` in `PersistentLangGraphChatService.sessions[session_id]`
- **Thread Safety**: Graph uses `InMemorySaver` for thread-isolated state—each thread has its own memory thread
- **Retrieval**: `message.content` for text, check `isinstance(message, HumanMessage|AIMessage)` for role

## Configuration & Environment

### Critical Environment Variables
```bash
OLLAMA_BASE_URL=http://localhost:11434          # Default local LLM
OLLAMA_EMBEDDING_MODEL=mxbai-embed-large:335m  # Embedding model
CHROMA_PERSIST_DIRECTORY=./data/chroma         # Vector DB location
OPENAI_API_KEY, GROQ_API_KEY, GEMINI_API_KEY   # For cloud providers
```

### Configuration Persistence
- Model configs stored in `./data/model_config.json` (created by ConfigService)
- Config changes propagate to ALL services via `service_manager.update_all_services()`
- API endpoint: `POST /api/config/models` to update (then call propagation)

## API Endpoint Patterns

### Response Format Standard
All endpoints follow this pattern:
```python
@router.post("/path", response_model=ResponseSchema)
async def endpoint_name(request: RequestSchema):
    try:
        # business logic
        return ResponseSchema(...)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

### Dependency Injection Pattern
```python
async def get_service():
    return service_manager.get_quiz_service()  # or create new instance

@router.post("/generate", response_model=ResponseModel)
async def generate(request: Request, service = Depends(get_service)):
    result = await service.method(request.param)
    return ResponseModel(**result)
```

### File Upload Pattern
- Use `UploadFile` from FastAPI with `Depends()`
- Call `DocumentProcessor.process_documents(files)` which handles validation and storage
- Returns `{"message": str, "file_names": List[str], "processed_count": int}`

## Data Models & Schemas

**Location**: `app/models/schemas.py`

Key patterns:
- Request schemas use `Optional` fields with defaults
- Response schemas inherit from `BaseModel`
- Provider/Model config uses `Enum` for provider choices
- Length/Type fields use string literals (validated by Pydantic)

## Common Development Tasks

### Adding a New API Endpoint
1. Create request/response schemas in `app/models/schemas.py`
2. Add route in new file `app/api/new_feature.py`
3. Import and register in `app/main.py` with `app.include_router(router, prefix="/api/feature")`
4. Use `ServiceManager` to access services via Depends()

### Updating Model Configuration
1. Modify field in schema → schema auto-propagates via ConfigService
2. ConfigService saves to JSON and notifies service_manager
3. Service_manager calls `update_all_services()` which rebuilds graphs if needed
4. LLM instances recreated with new config

### Adding Document Support
1. Add loader import in `DocumentProcessor.__init__()`
2. Add file extension case in `process_documents()`
3. Append to supported formats list in README
4. Test with example file in `./data/documents/`

## Testing & Debugging

### Server Startup
```bash
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Import Test (catch early dependency issues)
```bash
python -c "from app.main import app; print('✅ OK')"
```

### Debug Logging
- Services print status with emoji markers (🚀 startup, ⚠️ error, ✅ success)
- Chat service logs: provider, model name, message length, LLM call duration
- Look for "=" separator lines to identify operation blocks

### Common Issues
- **ModuleNotFoundError**: Run `pip install -r requirements.txt` after git pull
- **ChromaDB read errors**: Delete `./data/chroma/chroma.sqlite3` and restart (will rebuild on first upload)
- **Ollama connection**: Verify Ollama running at `OLLAMA_BASE_URL` endpoint
- **Session not found**: Session IDs are temp—clear old sessions with `DELETE /api/chat/sessions/{id}`

## File Organization

```
app/
├── main.py                 # FastAPI app + startup
├── api/                    # Route handlers
│   ├── chat.py, quiz.py, flashcards.py, summary.py, upload.py, config.py
├── services/               # Business logic (stateless or singleton)
│   ├── service_manager.py  # Central service registry
│   ├── persistent_langgraph_chat_service.py  # Chat (SINGLETON)
│   ├── document_processor.py
│   ├── model_factory.py
│   └── {quiz,flashcard,summary,config}_service.py
├── models/
│   └── schemas.py          # Pydantic request/response models
└── utils/
    └── defaults.py         # Default configurations
data/
├── chroma/                 # ChromaDB vector store (persistent)
├── documents/              # Uploaded files
└── model_config.json       # Current model configuration
```

## Performance Considerations

- **Embeddings**: Generated once on upload, stored in ChromaDB (expensive operation)
- **Graph Recreation**: Only happens on model config change, otherwise reused
- **Async/Await**: Used for I/O-bound operations (LLM calls, file I/O)
- **Session Cleanup**: Manual cleanup via DELETE endpoint (sessions are in-memory, cleared on restart)

## Key Gotchas

1. **ConversationBufferMemory is deprecated**—use simple list of BaseMessage objects
2. **Model config changes require service manager propagation**—don't just update ConfigService
3. **DocumentProcessor is NOT singleton**—create new instance per request or reuse via Depends()
4. **ChromaDB persistence uses SQLite**—deleting database requires server restart to rebuild
5. **LangGraph state is thread-isolated**—each session thread maintains separate memory
