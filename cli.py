import typer
from rich import print
from query import ask

app = typer.Typer()


@app.command()
def ask_policy(scenario: str = typer.Option(...), question: str = typer.Option(...)):
    answer, sources = ask(question, scenario)

    print("[bold green]Answer:[/bold green]")
    print(answer)

    print("\n[bold cyan]Sources:[/bold cyan]")
    for s in sources:
        print(f"- {s['source']}")


if __name__ == "__main__":
    app()
