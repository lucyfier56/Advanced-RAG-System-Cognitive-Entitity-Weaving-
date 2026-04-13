"""
Unit tests for RRFRanker
"""
import pytest
from src.core.rrf_ranker import RRFRanker
from src.core.data_models import RankedList, RankedDocument


class TestRRFRanker:
    """Tests for RRFRanker class"""
    
    @pytest.fixture
    def rrf_ranker(self):
        """Create RRFRanker with default k=60"""
        return RRFRanker(k=60)
    
    def test_empty_input_lists(self, rrf_ranker):
        """Test handling of empty input lists"""
        bm25_list = RankedList()
        vector_list = RankedList()
        
        result = rrf_ranker.fuse_rankings(bm25_list, vector_list)
        assert len(result) == 0
    
    def test_empty_bm25_list(self, rrf_ranker):
        """Test when BM25 list is empty"""
        bm25_list = RankedList()
        vector_list = RankedList()
        
        doc = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=1,
            score=0.9,
            source="vector"
        )
        vector_list.add(doc)
        
        result = rrf_ranker.fuse_rankings(bm25_list, vector_list)
        assert len(result) == 1
        assert result.documents[0].id == "doc1"
    
    def test_empty_vector_list(self, rrf_ranker):
        """Test when vector list is empty"""
        bm25_list = RankedList()
        vector_list = RankedList()
        
        doc = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=1,
            score=0.9,
            source="bm25"
        )
        bm25_list.add(doc)
        
        result = rrf_ranker.fuse_rankings(bm25_list, vector_list)
        assert len(result) == 1
        assert result.documents[0].id == "doc1"
    
    def test_single_document_in_both_lists(self, rrf_ranker):
        """Test document appearing in both lists gets higher RRF score"""
        bm25_list = RankedList()
        vector_list = RankedList()
        
        # Same document in both lists
        doc_bm25 = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=1,
            score=10.0,
            source="bm25"
        )
        doc_vector = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=1,
            score=0.95,
            source="vector"
        )
        
        bm25_list.add(doc_bm25)
        vector_list.add(doc_vector)
        
        result = rrf_ranker.fuse_rankings(bm25_list, vector_list)
        
        assert len(result) == 1
        # RRF score should be 2 * (1/(60+1)) = 2/61
        expected_score = 2.0 / 61.0
        assert abs(result.documents[0].score - expected_score) < 0.001
    
    def test_disjoint_lists(self, rrf_ranker):
        """Test lists with no overlapping documents"""
        bm25_list = RankedList()
        vector_list = RankedList()
        
        # Different documents in each list
        doc1 = RankedDocument(
            id="doc1",
            title="Test 1",
            content="Content 1",
            rank=1,
            score=10.0,
            source="bm25"
        )
        doc2 = RankedDocument(
            id="doc2",
            title="Test 2",
            content="Content 2",
            rank=1,
            score=0.95,
            source="vector"
        )
        
        bm25_list.add(doc1)
        vector_list.add(doc2)
        
        result = rrf_ranker.fuse_rankings(bm25_list, vector_list)
        
        assert len(result) == 2
        # Both should have same RRF score (1/(60+1))
        assert abs(result.documents[0].score - result.documents[1].score) < 0.001
    
    def test_rrf_score_calculation(self, rrf_ranker):
        """Test RRF score calculation formula"""
        bm25_list = RankedList()
        vector_list = RankedList()
        
        # Document at rank 1 in BM25, rank 2 in vector
        doc_bm25 = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=1,
            score=10.0,
            source="bm25"
        )
        doc_vector = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=2,
            score=0.9,
            source="vector"
        )
        
        bm25_list.add(doc_bm25)
        vector_list.add(doc_vector)
        
        result = rrf_ranker.fuse_rankings(bm25_list, vector_list)
        
        # RRF = 1/(60+1) + 1/(60+2) = 1/61 + 1/62
        expected_score = (1.0 / 61.0) + (1.0 / 62.0)
        assert abs(result.documents[0].score - expected_score) < 0.001
    
    def test_metadata_preservation(self, rrf_ranker):
        """Test that original ranks and scores are preserved in metadata"""
        bm25_list = RankedList()
        vector_list = RankedList()
        
        doc_bm25 = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=1,
            score=10.5,
            source="bm25"
        )
        doc_vector = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=3,
            score=0.87,
            source="vector"
        )
        
        bm25_list.add(doc_bm25)
        vector_list.add(doc_vector)
        
        result = rrf_ranker.fuse_rankings(bm25_list, vector_list)
        
        metadata = result.documents[0].metadata
        assert metadata["bm25_rank"] == 1
        assert metadata["vector_rank"] == 3
        assert metadata["bm25_score"] == 10.5
        assert metadata["vector_score"] == 0.87
    
    def test_sorting_by_rrf_score(self, rrf_ranker):
        """Test that results are sorted by RRF score descending"""
        bm25_list = RankedList()
        vector_list = RankedList()
        
        # doc1: rank 1 in both (highest RRF)
        # doc2: rank 2 in BM25, not in vector
        # doc3: rank 3 in BM25, not in vector
        
        for i in range(1, 4):
            doc = RankedDocument(
                id=f"doc{i}",
                title=f"Test {i}",
                content=f"Content {i}",
                rank=i,
                score=10.0 - i,
                source="bm25"
            )
            bm25_list.add(doc)
        
        doc_vector = RankedDocument(
            id="doc1",
            title="Test 1",
            content="Content 1",
            rank=1,
            score=0.95,
            source="vector"
        )
        vector_list.add(doc_vector)
        
        result = rrf_ranker.fuse_rankings(bm25_list, vector_list)
        
        # doc1 should be first (appears in both)
        assert result.documents[0].id == "doc1"
        # Scores should be descending
        for i in range(len(result.documents) - 1):
            assert result.documents[i].score >= result.documents[i + 1].score
    
    def test_equal_scores(self, rrf_ranker):
        """Test handling of documents with equal RRF scores"""
        bm25_list = RankedList()
        vector_list = RankedList()
        
        # Two documents at same rank in BM25
        doc1 = RankedDocument(
            id="doc1",
            title="Test 1",
            content="Content 1",
            rank=1,
            score=10.0,
            source="bm25"
        )
        doc2 = RankedDocument(
            id="doc2",
            title="Test 2",
            content="Content 2",
            rank=1,
            score=9.5,
            source="vector"
        )
        
        bm25_list.add(doc1)
        vector_list.add(doc2)
        
        result = rrf_ranker.fuse_rankings(bm25_list, vector_list)
        
        # Both should have same RRF score
        assert len(result) == 2
        assert abs(result.documents[0].score - result.documents[1].score) < 0.001
    
    def test_custom_k_parameter(self):
        """Test RRF with custom k parameter"""
        ranker = RRFRanker(k=10)
        
        bm25_list = RankedList()
        vector_list = RankedList()
        
        # Add same document to both lists
        doc_bm25 = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=1,
            score=10.0,
            source="bm25"
        )
        doc_vector = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=1,
            score=0.9,
            source="vector"
        )
        
        bm25_list.add(doc_bm25)
        vector_list.add(doc_vector)
        
        result = ranker.fuse_rankings(bm25_list, vector_list)
        
        # RRF score should be 2 * 1/(10+1) = 2/11
        expected_score = 2.0 / 11.0
        assert abs(result.documents[0].score - expected_score) < 0.001
