import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
from typing import Set, List, Dict

class WebScraper:
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.domain = urlparse(base_url).netloc
        self.visited: Set[str] = set()
        self.pages_content: List[Dict[str, str]] = []

    def is_valid_url(self, url: str) -> bool:
        parsed = urlparse(url)
        return parsed.netloc == self.domain and parsed.scheme in ["http", "https"]

    def scrape(self, max_pages: int = 100):
        queue = [self.base_url]

        while queue and len(self.visited) < max_pages:
            url = queue.pop(0)
            if url in self.visited:
                continue

            print(f"Scraping: {url}")
            try:
                response = requests.get(url, timeout=10)
                if response.status_code != 200:
                    continue

                self.visited.add(url)
                soup = BeautifulSoup(response.text, 'html.parser')

                # Extract text
                # Remove script and style elements
                for script_or_style in soup(["script", "style"]):
                    script_or_style.decompose()

                text = soup.get_text(separator=' ', strip=True)
                self.pages_content.append({
                    "url": url,
                    "text": text
                })

                # Find more links
                for a_tag in soup.find_all('a', href=True):
                    link = urljoin(url, a_tag['href'])
                    # Remove fragment
                    link = link.split('#')[0]
                    if self.is_valid_url(link) and link not in self.visited:
                        queue.append(link)

                # Be nice to the server
                time.sleep(0.1)

            except Exception as e:
                print(f"Error scraping {url}: {e}")

        return self.pages_content

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        scraper = WebScraper(sys.argv[1])
        content = scraper.scrape(max_pages=5)
        for page in content:
            print(f"--- {page['url']} ---")
            print(page['text'][:200] + "...")
