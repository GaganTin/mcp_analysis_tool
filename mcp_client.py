import asyncio
import nest_asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

nest_asyncio.apply()

async def main():

    server_params = StdioServerParameters(
        command="python",
        args=["mcp_server.py"],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # List available tools
            tools_result = await session.list_tools()
            print("Available tools:")
            for tool in tools_result.tools:
                print(f"  - {tool.name}: {tool.description}")
            print("\n")

            while True:
                print("Examples:")
                print("  - '1142.HK 20MA'")
                print("  - 'Which stock performed the best yesterday?'")
                print("  - 'Analyze the latest stock summary'")
                print("  - 'exit' to quit")
                print("-" * 60)
                
                user_input = input("\nYour query: ").strip()
                
                if user_input.lower() in ['exit']:
                    break
                
                if not user_input:
                    continue
                
                try:
                    result = await session.call_tool(
                        "natural_language_query", 
                        arguments={"user_input": user_input}
                    )

                    print("=" * 60)
                    print(f"\nAnalysis Result:")
                    print(result.content[0].text)
                    print("=" * 60)
                    print('\n')

                except Exception as e:
                    print(f"Error: {str(e)}")
                    print("\nPlease try rephrasing your question or use more specific terms.")
                
                input("\nPress Enter to continue...")


if __name__ == "__main__":
    asyncio.run(main())