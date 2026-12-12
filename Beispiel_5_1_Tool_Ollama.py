##############################################
# Name: Beispiel_4_1_Tool_Ollama.py
# Zweck: LLM-Anfrage nur mit Tool-Funktion
#        Einfacher Rechner
##############################################

from ollama import chat
from typing import List, Dict, Callable
from time import perf_counter
import inspect

class Tool:
    """
    A class representing a reusable piece of code (Tool).

    Attributes:
        name (str): Name of the tool.
        description (str): A textual description of what the tool does.
        func (callable): The function this tool wraps.
        arguments (list): A list of arguments.
        outputs (str or list): The return type(s) of the wrapped function.
    """
    def __init__(self,
                 name: str,
                 description: str,
                 func: Callable,
                 arguments: list,
                 outputs: str):
        self.name = name
        self.description = description
        self.func = func
        self.arguments = arguments
        self.outputs = outputs

    def to_string(self) -> str:
        """
        Return a string representation of the tool,
        including its name, description, arguments, and outputs.
        """
        args_str = ", ".join([
            f"{arg_name}: {arg_type}" for arg_name, arg_type in self.arguments
        ])

        return (
            f"Tool Name: {self.name},"
            f" Description: {self.description},"
            f" Arguments: {args_str},"
            f" Outputs: {self.outputs}"
        )

    def __call__(self, *args, **kwargs):
        """
        Invoke the underlying function (callable) with provided arguments.
        """
        return self.func(*args, **kwargs)

def tool(func):
    """
    A decorator that creates a Tool instance from the given function.
    """
    # Get the function signature
    signature = inspect.signature(func)

    # Extract (param_name, param_annotation) pairs for inputs
    arguments = []
    for param in signature.parameters.values():
        annotation_name = (
            param.annotation.__name__
            if hasattr(param.annotation, '__name__')
            else str(param.annotation)
        )
        arguments.append((param.name, annotation_name))

    # Determine the return annotation
    return_annotation = signature.return_annotation
    if return_annotation is inspect._empty:
        outputs = "No return annotation"
    else:
        outputs = (
            return_annotation.__name__
            if hasattr(return_annotation, '__name__')
            else str(return_annotation)
        )

    # Use the function's docstring as the description (default if None)
    description = func.__doc__ or "No description provided."

    # The function name becomes the Tool name
    name = func.__name__

    # Return a new Tool instance
    return Tool(
        name=name,
        description=description,
        func=func,
        arguments=arguments,
        outputs=outputs
    )

def generate_response(messages: List[Dict]) -> str:
    """Frage das Modell ab und führe angeforderte Tools aus."""

    model = "qwen3-coder:30b"

    # Erlaubte Tools: Name -> aufrufbares Tool-Objekt
    available_tools = {
        calculator.name: calculator,
        divisor.name: divisor,
    }

    # Ursprüngliche Python-Funktionen für Ollamas Tool-Definition.
    ollama_tools = [
        registered_tool.func
        for registered_tool in available_tools.values()
    ]

    # Lokale Kopie: Die übergebene Nachrichtenliste bleibt unverändert.
    conversation = list(messages)

    # Begrenzung verhindert eine endlose Folge von Tool-Aufrufen.
    for i in range(5):
        response = chat(
            model=model,
            messages=conversation,
            tools=ollama_tools,
        )

        # Auch die Tool-Anforderung des Assistenten gehört zum Verlauf.
        conversation.append(response.message)

        # Keine Tool-Anforderung: Die normale Antwort ist fertig.
        if not response.message.tool_calls:
            #return response.message.content or "", calculator_result
            return calculator_result

        # Das Modell kann mehrere Tool-Aufrufe zurückgeben.
        for tool_call in response.message.tool_calls:
            tool_name = tool_call.function.name
            arguments = tool_call.function.arguments

            selected_tool = available_tools.get(tool_name)

            if selected_tool is None:
                raise ValueError(
                    f"Das Modell hat ein unbekanntes Tool angefordert: "
                    f"{tool_name}"
                )

            #print(f"Tool angefordert: {tool_name}({arguments})")

            # Hier wird deine Python-Funktion tatsächlich ausgeführt.
            result = selected_tool(**arguments)
            if tool_name == "calculator" or tool_name == "divisor":
                calculator_result = result

            #print(f"Tool-Ergebnis: {calculator_result}")

            # Ergebnis an das Modell zurückgeben.
            conversation.append({
                "role": "tool",
                "tool_name": tool_name,
                "content": str(result),
            })

    raise RuntimeError(
        "Nach 5 Modellabfragen liegt keine abschliessende Antwort vor."
    )

@tool
def calculator(a: int, b: int) -> int:
    """Multiply two integers.

    Args:
        a: The first integer.
        b: The second integer.

    Returns:
        The product of the two integers.
    """
    print(f"Verwende Funktion calculator mit a={a}, b={b}")
    return a * b

@tool
def divisor(a: int, b: int) -> float:
    """Divide two integers.

    Args:
        a: The first integer.
        b: The second integer.

    Returns:
        The quotient of the two integers.
    """
    print(f"Verwende Funktion divisor mit a={a}, b={b}")
    return a / b

# Main

messages = [
    {"role": "system", 
     "content": (
            "Du bist ein hilfreicher Assistent. "
            "Verwende für die Multiplikation zweier ganzer Zahlen "
            "immer das Tool calculator. "
            "Verwende für die Division zweier ganzer Zahlen "
                        "immer das Tool divisor. "
            "Sobald das Tool-Ergebnis vorliegt, antworte auf Deutsch "
            "und nenne das Ergebnis."
        ),
    },
    {
        "role": "user",
        "content": "Wie viel ist 600 / 30?",
    },
]

start=perf_counter()
response = generate_response(messages)
end=perf_counter()

dauer=f"Dauer: {round(end-start,6)} Sec"
print(response, dauer)



