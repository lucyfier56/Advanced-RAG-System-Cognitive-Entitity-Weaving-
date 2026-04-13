#!/usr/bin/env python3
"""
Quick test script for Advanced RAG System
"""

import requests
import json
import time
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

console = Console()

API_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    console.print("\n[yellow]Testing health endpoint...[/yellow]")
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            console.print("[green]✅ Health check passed[/green]")
            return True
        else:
            console.print(f"[red]❌ Health check failed: {response.status_code}[/red]")
            return False
    except Exception as e:
        console.print(f"[red]❌ Cannot connect to API: {e}[/red]")
        console.print("[yellow]Make sure the API server is running: uvicorn src.api.main:app --reload[/yellow]")
        return False

def test_query(question, description="Test Query"):
    """Test a query"""
    console.print(f"\n[cyan]{'='*80}[/cyan]")
    console.print(f"[bold cyan]{description}[/bold cyan]")
    console.print(f"[cyan]{'='*80}[/cyan]")
    console.print(f"\n[yellow]Question:[/yellow] {question}\n")
    
    payload = {
        "question": question,
        "groundedness_threshold": 0.85,
        "completeness_threshold": 0.75,
        "enable_self_correction": True,
        "max_correction_iterations": 3,
        "top_k": 12
    }
    
    try:
        start_time = time.time()
        response = requests.post(
            f"{API_URL}/ask",
            json=payload,
            timeout=60
        )
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            
            # Display answer
            console.print(Panel(
                result.get('answer', 'No answer provided'),
                title="[bold green]Answer[/bold green]",
                border_style="green"
            ))
            
            # Display quality report
            quality = result.get('quality_report', {})
            table = Table(title="Quality Report", show_header=True)
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")
            
            table.add_row("Groundedness", f"{quality.get('groundedness_score', 0):.2f}")
            table.add_row("Completeness", f"{quality.get('completeness_score', 0):.2f}")
            table.add_row("Citation Coverage", f"{quality.get('citation_coverage', 0):.2f}")
            table.add_row("Has Attribution", "✅" if quality.get('has_attribution') else "❌")
            table.add_row("Passed Quality Gates", "✅" if quality.get('passed_quality_gates') else "❌")
            table.add_row("Correction Iterations", str(quality.get('correction_iterations', 0)))
            table.add_row("Retrieval Intent", quality.get('retrieval_intent', 'N/A'))
            table.add_row("Evidence Count", str(quality.get('evidence_count', 0)))
            
            console.print(table)
            
            # Display citations
            citations = result.get('citations', [])
            if citations:
                console.print(f"\n[bold cyan]Citations ({len(citations)}):[/bold cyan]")
                for i, citation in enumerate(citations[:5], 1):  # Show first 5
                    console.print(f"\n[yellow][{i}][/yellow] {citation.get('source_title', 'Unknown')}")
                    console.print(f"    Confidence: {citation.get('confidence', 0):.2f}")
                    excerpt = citation.get('excerpt', '')[:100]
                    console.print(f"    Excerpt: {excerpt}...")
            
            # Display performance
            console.print(f"\n[bold]Performance:[/bold]")
            console.print(f"  Processing Time: {result.get('processing_time_seconds', elapsed):.2f}s")
            console.print(f"  Request ID: {result.get('request_id', 'N/A')}")
            
            return True
        else:
            console.print(f"[red]❌ Query failed: {response.status_code}[/red]")
            console.print(f"[red]{response.text}[/red]")
            return False
            
    except requests.exceptions.Timeout:
        console.print("[red]❌ Request timed out (>60s)[/red]")
        return False
    except Exception as e:
        console.print(f"[red]❌ Error: {e}[/red]")
        return False

def main():
    """Main test function"""
    console.print(Panel.fit(
        "[bold cyan]Advanced RAG System - Test Suite[/bold cyan]",
        border_style="cyan"
    ))
    
    # Test health
    if not test_health():
        return
    
    # Test queries
    test_cases = [
        {
            "question": "What are the key principles of trademark law?",
            "description": "Test 1: Legal Query (Lookup Intent)"
        },
        {
            "question": "What are the symptoms and treatment options for diabetes?",
            "description": "Test 2: Medical Query (Lookup Intent)"
        },
        {
            "question": "Explain how neural networks work and their applications.",
            "description": "Test 3: Technical Query (Lookup Intent)"
        },
        {
            "question": "Compare the differences between Type 1 and Type 2 diabetes.",
            "description": "Test 4: Comparison Query (Graph Intent)"
        }
    ]
    
    results = []
    for test_case in test_cases:
        success = test_query(
            test_case["question"],
            test_case["description"]
        )
        results.append(success)
        time.sleep(1)  # Brief pause between tests
    
    # Summary
    console.print(f"\n[cyan]{'='*80}[/cyan]")
    console.print("[bold cyan]Test Summary[/bold cyan]")
    console.print(f"[cyan]{'='*80}[/cyan]")
    passed = sum(results)
    total = len(results)
    console.print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        console.print("[bold green]✅ All tests passed![/bold green]")
    else:
        console.print(f"[bold yellow]⚠️  {total - passed} test(s) failed[/bold yellow]")

if __name__ == "__main__":
    main()
