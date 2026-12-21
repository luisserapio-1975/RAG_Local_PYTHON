# RAG Local PYTHON

Aplicação local de **RAG (Retrieval-Augmented Generation)** para pesquisar documentos e conversar com um modelo de linguagem executado pelo [Ollama](https://ollama.com/).
A interface é apresentada por um chatbot chamado "Lampião" <img width="439" height="390" alt="Chatbot Lampiao" src="https://github.com/user-attachments/assets/077bae19-6ba0-4b0d-af26-ee597d929e70" />

Todas as respostas estão em português; as respostas incluem citações das fontes consultadas.

> Depois de instalar as dependências e descarregar um modelo, a aplicação comunica por omissão com o Ollama local. Não utiliza APIs externas de IA.

## Funcionalidades

- Leitura de ficheiros PDF, TXT, Markdown, CSV, JSON e DOCX na pasta `docs/`.
- Pesquisa híbrida local com BM25 e TF-IDF, sem necessidade de modelos de embeddings.
- Seleção de modelos instalados no Ollama e respostas em streaming.
- Fontes consultadas com página, excerto e relevância.
- Seleção dos documentos a pesquisar; upload e reindexação pela interface.
- Indicadores do modelo ativo, documentos selecionados, chunks indexadas e fonte mais relevante.
- Estado de pesquisa “Pensando” enquanto são pesquisados os chunks.
- Exportação de respostas ou da conversa em TXT.
- Interface responsiva, tema claro/escuro e recursos estáticos locais.
- Cache de indexação em `.rag_cache/` para acelerar arranques seguintes.

## Requisitos

- Python 3.10 ou superior.
- [Ollama](https://ollama.com/download) instalado e em execução.
- Um modelo descarregado no Ollama. Por exemplo, `llama3.2:3b`.

## Instalação e execução

### 1. Obter o projeto

Clona o repositório publicado no GitHub ou descarrega o código-fonte e abre um terminal na pasta do projeto.

### 2. Criar um ambiente virtual e instalar dependências

**Windows (PowerShell):**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux ou macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Iniciar o Ollama e descarregar um modelo

Instala o Ollama, inicia-o e descarrega um modelo. Este exemplo usa `llama3.2:3b`; também podes escolher outro modelo instalado na interface.

```bash
ollama pull llama3.2:3b
```

### 4. Iniciar a aplicação

Com o ambiente virtual ativo:

```bash
python app.py
```

No Windows, também podes iniciar a aplicação com `iniciar_rag.bat`.

Abre [http://127.0.0.1:5000](http://127.0.0.1:5000) no navegador. Na primeira execução, os documentos existentes em `docs/` são indexados.

## Utilizar os teus documentos

Coloca os ficheiros que pretendes consultar na pasta `docs/`. A aplicação aceita `.pdf`, `.txt`, `.md`, `.csv`, `.json` e `.docx`, com um limite de upload de 100 MB por ficheiro.

Por omissão, cada chunk tem 900 caracteres e uma sobreposição de 180 caracteres. A interface permite selecionar documentos, adicionar ficheiros e reindexar a pasta. A cache é guardada localmente em `.rag_cache/`.

## Configuração

As variáveis de ambiente são opcionais:

| Variável | Valor por omissão | Descrição |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Endereço da API local do Ollama. |
| `HOST` | `127.0.0.1` | Endereço em que o servidor Flask aceita ligações. |
| `PORT` | `5000` | Porta do servidor web. |

Exemplo em PowerShell:

```powershell
$env:OLLAMA_HOST = "http://localhost:11434"
$env:PORT = "5000"
python app.py
```

## API local

| Método | Rota | Descrição |
| --- | --- | --- |
| `GET` | `/api/status` | Estado do Ollama, modelos e índice de documentos. |
| `GET` | `/api/models` | Lista os modelos disponíveis no Ollama. |
| `GET` | `/api/documents` | Resumo dos documentos indexados. |
| `POST` | `/api/reindex` | Reindexa a pasta `docs/`. |
| `POST` | `/api/upload` | Adiciona e indexa um ficheiro. |
| `POST` | `/api/ask` | Pesquisa documentos e transmite a resposta em SSE. |
| `POST` | `/api/export` | Exporta respostas em TXT. |

## Estrutura

```text
.
├── app.py                  # Aplicação Flask e endpoints
├── rag_engine.py           # Leitura, chunking, cache e pesquisa
├── ollama_client.py        # Cliente da API local do Ollama
├── requirements.txt        # Dependências Python
├── iniciar_rag.bat         # Atalho de execução para Windows
├── docs/                   # Documentos locais para indexação
├── templates/
│   └── index.html          # Interface web
└── static/
    ├── app.js              # Interações, pesquisa e streaming
    ├── style.css           # Estilos e temas
    ├── python-logo.svg     # Logótipo Python usado pela interface
    └── Chatbot Lampiao.gif # Imagem do assistente
```

## Publicar no GitHub com fontes gratuitas

- Todos os livros estão na internet de forma gratuita para aprendizagem em PYTHON
- O logótipo Python é uma marca registada da Python Software Foundation e é usado para identificar a aplicação como um projeto Python. Consulta as [orientações oficiais sobre o logótipo](https://www.python.org/community/logos/).

## Exercicio - RAG de Ambiente Local desenvolvido por Luis Serápio em contexto de aula "Programar com Inteligênçia Artificial"
