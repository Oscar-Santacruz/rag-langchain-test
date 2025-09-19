import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

def process_pdf_and_get_retriever(file_path):
    """
    Carga, divide y procesa un archivo PDF para crear un retriever.
    """
    print(f"Cargando el archivo: {file_path}")
    # 1. Cargar el documento PDF
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    print("Dividiendo el documento en trozos...")
    # 2. Dividir el texto en trozos más pequeños (chunks)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    print("Creando embeddings y almacenándolos en ChromaDB...")
    # 3. Crear embeddings y almacenarlos en una base de datos vectorial (Chroma)
    # OpenAIEmbeddings() se encargará de usar la API key de las variables de entorno.
    vectorstore = Chroma.from_documents(documents=texts, embedding=OpenAIEmbeddings())

    print("Procesamiento del PDF completado.")
    # 4. Crear un "retriever" que buscará en la base de datos vectorial.
    # k=3 significa que devolverá los 3 trozos de texto más relevantes para la pregunta.
    return vectorstore.as_retriever(search_kwargs={"k": 3})

def main():
    """
    Función principal para ejecutar el chatbot de preguntas y respuestas.
    """
    # Carga las variables de entorno del archivo .env (importante para la API key)
    load_dotenv()

    # Comprueba si la API key de OpenAI está configurada
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: La variable de entorno OPENAI_API_KEY no está configurada.")
        print("Por favor, crea un archivo .env y añade 'OPENAI_API_KEY=tu_clave_aqui'")
        return

    # --- Configuración ---
    # Define la ruta al archivo PDF que quieres usar.
    # ¡Asegúrate de que este archivo exista en el directorio 'data'!
    pdf_path = "data/documento.pdf"

    if not os.path.exists(pdf_path):
        print(f"Error: El archivo '{pdf_path}' no se encuentra.")
        print("Por favor, asegúrate de colocar tu PDF en el directorio 'data' y que el nombre coincida.")
        return

    # Procesa el PDF y obtiene el retriever
    retriever = process_pdf_and_get_retriever(pdf_path)

    # Crea la cadena de preguntas y respuestas (RetrievalQA)
    # Usará el modelo gpt-3.5-turbo por defecto, que es rápido y económico.
    qa_chain = RetrievalQA.from_chain_type(
        llm=ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0),
        chain_type="stuff", # 'stuff' es el método más simple: pone todo en el prompt
        retriever=retriever,
        return_source_documents=True # Opcional: para ver qué trozos usó para responder
    )

    print("\n--- Chat con tu PDF --- (escribe 'salir' para terminar)")
    while True:
        query = input("\nTu pregunta: ")
        if query.lower() == 'salir':
            break
        if not query:
            continue

        # Ejecuta la cadena y obtén la respuesta
        result = qa_chain.invoke({"query": query})
        
        print("\nRespuesta:")
        print(result["result"])

        # Opcional: Imprime los documentos fuente que se usaron para la respuesta
        # print("\n--- Fuentes ---")
        # for doc in result["source_documents"]:
        #     print(f"- Página {doc.metadata.get('page', '?')}: {doc.page_content[:150]}...")

if __name__ == "__main__":
    main()
