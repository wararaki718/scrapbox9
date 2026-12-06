from dotenv import load_dotenv
from langfuse import get_client, observe

@observe(name="connection-test")
def test_connection():
    print("Tracing test...")


def main() -> None:
    # load environment variables from .env file
    load_dotenv()

    # initialize Langfuse client
    langfuse = get_client()

    # check authentication and run test connection
    print("Auth check:", langfuse.auth_check())
    test_connection()
    langfuse.flush()

    print("DONE")


if __name__ == "__main__":
    main()
