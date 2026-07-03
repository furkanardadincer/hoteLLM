"""
Vector Store v3 - Section-Based Chunking
Her otelin içeriğini bölümlere ayırarak indeksler (## başlıklarına göre)
"""
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Any
from pathlib import Path
import json
import re
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import CHROMA_DB_DIR, COLLECTION_NAME, EMBEDDING_MODEL, KNOWLEDGE_BASE_DIR

class VectorStoreV3:
    """
    Section-Based Chunking Vector Store
    Her otel dokümanı bölümlere ayrılarak indekslenir.
    Bu sayede daha granüler arama yapılabilir.
    """
    def __init__(self, persist_dir: Path = None):
        if persist_dir is None:
            persist_dir = CHROMA_DB_DIR
        
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        
        # Multilingual embedding function
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME + "_v3_section",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
        
        # chunk_id -> hotel_id mapping
        self.chunk_to_hotel = {}
        
        print(f"VectorStoreV3 (Section-Based) initialized. Chunks: {self.collection.count()}")
    
    def _split_into_sections(self, doc: Dict) -> List[Dict]:
        """
        Otel dokümanını bölümlere ayırır.
        Her bölüm ayrı bir chunk olarak indekslenir.
        """
        hotel_id = doc.get('id', '')
        name = doc.get('name', '')
        city = doc.get('city', '')
        rating = doc.get('rating', 0)
        content = doc.get('content_tr', '')
        amenities = doc.get('amenities', [])
        
        if not content:
            # content_tr yoksa basit bir içerik oluştur
            content = f"# {name}\n\n## Konum\n{city}\n\n## Değerlendirme\nPuanı: {rating}/5"
        
        chunks = []
        
        # Bölümlere ayır (## ile başlayan başlıklar)
        sections = re.split(r'\n(?=## )', content)
        
        for i, section in enumerate(sections):
            section = section.strip()
            if section and len(section) > 20:  # Çok kısa bölümleri atla
                chunk_id = f"{hotel_id}_section_{i}"
                
                # Her chunk'a otel ismi ve şehir bilgisi ekle (bağlam için)
                enriched_section = f"[{name} - {city}]\n{section}"
                
                # Önemli olanaklarla zenginleştir (ilk section için)
                if i == 0 and amenities:
                    key_amenities = ', '.join(amenities[:8])
                    enriched_section += f"\nOlanaklar: {key_amenities}"
                
                chunks.append({
                    'chunk_id': chunk_id,
                    'hotel_id': hotel_id,
                    'content': enriched_section,
                    'metadata': {
                        'name': name,
                        'city': city,
                        'rating': str(rating),
                        'source_id': hotel_id,
                        'section_index': i
                    }
                })
        
        return chunks
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        Dokümanları section-based chunks olarak ekler.
        """
        if not documents:
            print("No documents to add.")
            return
        
        all_chunks = []
        for doc in documents:
            chunks = self._split_into_sections(doc)
            all_chunks.extend(chunks)
            
            # Map chunks to hotels
            for chunk in chunks:
                self.chunk_to_hotel[chunk['chunk_id']] = chunk['hotel_id']
        
        if all_chunks:
            ids = [c['chunk_id'] for c in all_chunks]
            contents = [c['content'] for c in all_chunks]
            metadatas = [c['metadata'] for c in all_chunks]
            
            batch_size = 100
            for i in range(0, len(ids), batch_size):
                self.collection.add(
                    ids=ids[i:i+batch_size],
                    documents=contents[i:i+batch_size],
                    metadatas=metadatas[i:i+batch_size]
                )
            print(f"Added {len(ids)} section chunks from {len(documents)} hotels to VectorStoreV3.")
    
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Section-based arama. Dönen sonuçlar chunk bazında.
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        
        documents = []
        if results and results['ids']:
            for i, chunk_id in enumerate(results['ids'][0]):
                documents.append({
                    "id": chunk_id,
                    "hotel_id": results['metadatas'][0][i].get('source_id', ''),
                    "content": results['documents'][0][i] if results['documents'] else "",
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "distance": results['distances'][0][i] if results['distances'] else 0
                })
        
        return documents
    
    def search_hotels(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Section-based arama yapıp benzersiz otelleri döner.
        Aynı otelden birden fazla section gelebileceği için unique hotel döner.
        """
        # Daha fazla chunk al, sonra unique hotel seç
        results = self.search(query, k=k*3)
        
        seen_hotels = set()
        unique_results = []
        
        for r in results:
            hotel_id = r.get('hotel_id', r['metadata'].get('source_id', ''))
            if hotel_id not in seen_hotels:
                seen_hotels.add(hotel_id)
                # id'yi hotel_id olarak ayarla (uyumluluk için)
                r['id'] = hotel_id
                unique_results.append(r)
                
                if len(unique_results) >= k:
                    break
        
        return unique_results
    
    def clear(self):
        try:
            self.client.delete_collection(COLLECTION_NAME + "_v3_section")
        except:
            pass
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME + "_v3_section",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
        self.chunk_to_hotel = {}
        print("VectorStoreV3 cleared.")
    
    def count(self) -> int:
        return self.collection.count()


def ingest_knowledge_base_v3(kb_dir: Path = None):
    """Knowledge base'i v3 (section-based) vector store'a yükler."""
    if kb_dir is None:
        kb_dir = KNOWLEDGE_BASE_DIR
    
    vs = VectorStoreV3()
    vs.clear()
    
    documents = []
    for json_file in kb_dir.glob("*.json"):
        with open(json_file, 'r', encoding='utf-8') as f:
            doc = json.load(f)
            documents.append(doc)
    
    vs.add_documents(documents)
    print(f"V3 Section-Based: Ingested {vs.count()} chunks from {len(documents)} hotels.")
    return vs


if __name__ == "__main__":
    vs = ingest_knowledge_base_v3()
    
    # Test
    print("\n--- V3 Section-Based Search Test ---")
    queries = ["Maxx Royal Belek Golf Resort", "Kemer'de havuzlu otel", "Spa ve wellness"]
    for q in queries:
        print(f"\nQuery: {q}")
        results = vs.search_hotels(q, k=3)
        for r in results:
            print(f"  {r['id']}: {r['metadata'].get('name', '?')} (dist: {r['distance']:.4f})")
