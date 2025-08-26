"""LLM client configuration for vLLM integration.

This module provides ChatOpenAI client configured to connect to vLLM servers
via Nginx load balancer, enabling OpenAI-compatible API access to local models.
"""

import os
from typing import Optional, Dict, Any, List

from langchain_openai import ChatOpenAI
from langchain_core.language_models.chat_models import BaseChatModel


def get_llm(
    model: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    streaming: bool = True,
    **kwargs
) -> ChatOpenAI:
    """Create ChatOpenAI client configured for vLLM via Nginx.
    
    This function creates a ChatOpenAI instance that connects to vLLM servers
    through an Nginx load balancer. The vLLM servers provide an OpenAI-compatible
    API, allowing seamless integration with LangChain's ChatOpenAI client.
    
    Args:
        model: Model name served by vLLM (defaults to env LLM_MODEL)
        api_base: Base URL for the API (defaults to env OPENAI_API_BASE)
        api_key: API key for authentication (defaults to env OPENAI_API_KEY)
        temperature: Sampling temperature (defaults to env TEMPERATURE)
        max_tokens: Maximum output tokens (defaults to env MAX_OUTPUT_TOKENS)
        streaming: Enable streaming responses
        **kwargs: Additional parameters for ChatOpenAI
        
    Returns:
        Configured ChatOpenAI instance
        
    Raises:
        ValueError: If required configuration is missing
    """
    # Load from environment if not provided
    model = model or os.getenv("LLM_MODEL")
    api_base = api_base or os.getenv("OPENAI_API_BASE")
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    
    # Convert string env vars to appropriate types
    if temperature is None:
        temp_str = os.getenv("TEMPERATURE")
        temperature = float(temp_str) if temp_str else 0.2
    
    if max_tokens is None:
        tokens_str = os.getenv("MAX_OUTPUT_TOKENS")
        max_tokens = int(tokens_str) if tokens_str else 300
    
    # Validate required parameters
    if not model:
        raise ValueError("LLM model must be specified via model parameter or LLM_MODEL env var")
    
    if not api_base:
        raise ValueError("API base URL must be specified via api_base parameter or OPENAI_API_BASE env var")
    
    if not api_key:
        raise ValueError("API key must be specified via api_key parameter or OPENAI_API_KEY env var")
    
    print(f"Configuring ChatOpenAI for model '{model}' at '{api_base}'")
    
    # Create ChatOpenAI instance
    llm = ChatOpenAI(
        model=model,
        openai_api_base=api_base,
        openai_api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=streaming,
        **kwargs
    )
    
    return llm


def get_production_llm() -> ChatOpenAI:
    """Get LLM configured for production use with environment settings.
    
    Returns:
        Production-configured ChatOpenAI instance
    """
    return get_llm(
        streaming=True,
        request_timeout=60,  # 60 second timeout for requests
        max_retries=2,  # Retry failed requests
    )


def validate_llm_connection(llm: BaseChatModel, test_prompt: str = "Hello") -> Dict[str, Any]:
    """Validate that LLM connection is working.
    
    Args:
        llm: LLM instance to test
        test_prompt: Simple prompt to test with
        
    Returns:
        Dictionary with validation results
    """
    try:
        # Test simple completion
        from langchain_core.messages import HumanMessage
        
        messages = [HumanMessage(content=test_prompt)]
        response = llm.invoke(messages)
        
        # Check response structure
        has_content = bool(response.content)
        
        return {
            "status": "success",
            "response_has_content": has_content,
            "response_preview": str(response.content)[:100] if has_content else "",
            "response_type": type(response).__name__,
            "test_prompt": test_prompt
        }
        
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "error_type": type(e).__name__,
            "test_prompt": test_prompt
        }


def test_llm_streaming(llm: BaseChatModel, test_prompt: str = "Count to 5") -> Dict[str, Any]:
    """Test LLM streaming capability.
    
    Args:
        llm: LLM instance to test
        test_prompt: Prompt that should generate multiple tokens
        
    Returns:
        Dictionary with streaming test results
    """
    try:
        from langchain_core.messages import HumanMessage
        
        messages = [HumanMessage(content=test_prompt)]
        chunks = []
        
        # Collect streaming chunks
        for chunk in llm.stream(messages):
            if chunk.content:
                chunks.append(chunk.content)
        
        # Analyze streaming results
        total_content = "".join(chunks)
        
        return {
            "status": "success",
            "chunks_received": len(chunks),
            "total_content_length": len(total_content),
            "content_preview": total_content[:100],
            "streaming_working": len(chunks) > 1,  # Should get multiple chunks
            "test_prompt": test_prompt
        }
        
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "error_type": type(e).__name__,
            "test_prompt": test_prompt
        }


def get_llm_info(llm: ChatOpenAI) -> Dict[str, Any]:
    """Get information about LLM configuration.
    
    Args:
        llm: ChatOpenAI instance
        
    Returns:
        Dictionary with LLM configuration info
    """
    return {
        "model_name": llm.model_name,
        "openai_api_base": llm.openai_api_base,
        "temperature": llm.temperature,
        "max_tokens": llm.max_tokens,
        "streaming": llm.streaming,
        "request_timeout": getattr(llm, 'request_timeout', None),
        "max_retries": getattr(llm, 'max_retries', None),
    }


def create_llm_with_fallback(
    primary_config: Dict[str, Any],
    fallback_config: Optional[Dict[str, Any]] = None
) -> BaseChatModel:
    """Create LLM with optional fallback configuration.
    
    Args:
        primary_config: Primary LLM configuration
        fallback_config: Fallback configuration if primary fails
        
    Returns:
        LLM instance (primary or fallback)
    """
    try:
        # Try primary configuration
        llm = get_llm(**primary_config)
        
        # Validate it works
        validation = validate_llm_connection(llm)
        if validation["status"] == "success":
            print("Primary LLM configuration successful")
            return llm
        else:
            print(f"Primary LLM validation failed: {validation.get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"Primary LLM configuration failed: {e}")
    
    # Try fallback if provided
    if fallback_config:
        try:
            print("Trying fallback LLM configuration...")
            llm = get_llm(**fallback_config)
            
            validation = validate_llm_connection(llm)
            if validation["status"] == "success":
                print("Fallback LLM configuration successful")
                return llm
            else:
                print(f"Fallback LLM validation failed: {validation.get('error', 'Unknown error')}")
                
        except Exception as e:
            print(f"Fallback LLM configuration failed: {e}")
    
    # If we get here, both primary and fallback failed
    raise RuntimeError("Both primary and fallback LLM configurations failed")