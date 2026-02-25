import re
import requests
import pandas as pd
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

class IELTSCrawler:
    def __init__(self):
        self.headers = {"User-Agent": "Mozilla/5.0"}
        self.main_url = 'https://www.ielts-mentor.com/writing-sample/academic-writing-task-1'
        self.marker_pattern = re.compile(r"\b(?:sample|answer)\b", re.I)
        
        self.instructions = {}
        self.outputs = {}
        self.image_links = {}
    
    def get_all_links(self):
        """Get all links from pagination pages"""
        pagination_urls = [f'?start={i}' if i > 0 else '' 
                          for i in range(0, 340, 20)]
        
        all_links = []
        for pagination_url in pagination_urls:
            url = self.main_url + pagination_url
            try:
                response = requests.get(url, headers=self.headers)
                soup = BeautifulSoup(response.content, 'html.parser')
                links = [urljoin(self.main_url, a["href"])
                        for a in soup.select("table.category td.list-title a[href]")]
                all_links.extend(links)
            except Exception as e:
                print(f"Error fetching {url}: {e}")
        
        print(f"Found {len(all_links)} total links")
        new_all_links = all_links[261:]
        return new_all_links
    
    def extract_question(self, soup):
        """Extract question from page"""
        h3 = soup.select_one("h3:has(span[style*='008080'])")
        if not h3:
            s = soup.select_one("h3 span[style*='008080']")
            h3 = s.find_parent("h3") if s else None

        h3_text = h3.get_text(" ", strip=True) if h3 else ""
        first_strong = h3.find_next("strong") if h3 else None
        strong_text = first_strong.get_text(" ", strip=True) if first_strong else ""
        
        return (h3_text + ("\n" + strong_text if strong_text else "")).strip()
    
    def extract_images(self, soup, url):
        """Extract image URLs from page"""
        img_tags = soup.select(".item-page p img")
        image_urls = [urljoin(url, img.get("src", ""))
                     for img in img_tags if img.get("src")]
        
        # Filter out unwanted images
        return [u for u in image_urls
               if "/media/" not in urlparse(u).path and "/component" not in urlparse(u).path]
    
    def get_manual_images(self):
        """Get images manually from user input"""
        try:
            num_images = int(input("Enter number of images (or press Ctrl+C to save and exit): "))
            return [input(f"Enter image URL {i+1}: ") for i in range(num_images)]
        except KeyboardInterrupt:
            print("\n🔄 Interrupted during image input. Saving collected data...")
            raise
    
    def extract_markers(self, soup):
        """Extract answer markers from page"""
        markers = []
        for s in soup.select(".item-page p strong"):
            if self.marker_pattern.search(s.get_text(" ", strip=True)):
                markers.append(s)
        return markers
    
    def get_manual_outputs(self, markers):
        """Get outputs manually from user input"""
        outputs_array = []
        try:
            for i, marker in enumerate(markers):
                marker_name = marker.get_text(" ", strip=True)
                print(f"\nEnter output for marker '{marker_name}' (or press Ctrl+C to save and exit):")
                output_text = input("Output text: ")
                outputs_array.append(output_text)
        except KeyboardInterrupt:
            print(f"\n🔄 Interrupted during output input. Collected {len(outputs_array)} outputs so far.")
            raise
        return outputs_array
    
    def process_page(self, url):
        """Process a single page"""
        try:
            resp = requests.get(url, headers=self.headers)
            resp.encoding = "utf-8"
            soup = BeautifulSoup(resp.text, "html.parser")
            
            # Extract question
            question = self.extract_question(soup)
            print("PAGE:", url)
            print("QUESTION:\n", question, "\n")
            
            # Extract images
            image_urls = self.extract_images(soup, url)
            print("IMAGES:", image_urls, "\n")
            
            if not image_urls:
                print("No images found. Skipping this URL.")
                return
            
            # Extract markers and get outputs
            markers = self.extract_markers(soup)
            print("Found markers:", [m.get_text(" ", strip=True) for m in markers])
            print(f"Found {len(markers)} markers. Please provide {len(markers)} outputs.")
            
            outputs_array = self.get_manual_outputs(markers)
            print("All outputs collected:", [f"Output {i+1}: {len(out)} chars" 
                                           for i, out in enumerate(outputs_array)])
            
            # Store data
            self.instructions[url] = question
            self.outputs[url] = outputs_array
            self.image_links[url] = image_urls
            
        except KeyboardInterrupt:
            # Store partial data if we have some outputs
            if 'outputs_array' in locals() and outputs_array:
                self.instructions[url] = question
                self.outputs[url] = outputs_array
                self.image_links[url] = image_urls
            raise
        except Exception as e:
            print(f"❌ Error processing {url}: {e}")
    
    def save_to_csv(self, filename="ielts_data_part_4.csv"):
        """Save collected data to CSV file with arrays as JSON strings"""
        data_rows = []
        
        for url in self.instructions.keys():
            instruction = self.instructions[url]
            output_list = self.outputs[url]
            image_list = self.image_links[url]
            
            row = {
                'URL': url,
                'instruction': instruction,
                'image_links': str(image_list),  # Store as string representation of array
                'outputs': str(output_list)      # Store as string representation of array
            }
            
            data_rows.append(row)
        
        df = pd.DataFrame(data_rows)
        df.to_csv(filename, index=False, encoding='utf-8')
        print(f"✅ Data saved to {filename}")
        return filename
    
    def print_summary(self):
        """Print summary of collected data"""
        print(f"Processed {len(self.instructions)} pages:")
        print(f"- Instructions: {len(self.instructions)}")  
        print(f"- Outputs: {len(self.outputs)}")
        print(f"- Image links: {len(self.image_links)}")

        print("\nData summary:")
        for i, (url, instruction) in enumerate(self.instructions.items()):
            output_count = len(self.outputs[url])
            image_count = len(self.image_links[url])
            print(f"Page {i+1}: {output_count} outputs, {image_count} images")
            print(f"  URL: {url}")
            print(f"  Question preview: {instruction[:100]}...")
            for j, output in enumerate(self.outputs[url]):
                print(f"    Output {j+1}: {len(output)} chars")
            print()
    
    def crawl(self):
        """Main crawling function"""
        all_links = self.get_all_links()
        
        try:
            for url in all_links:
                self.process_page(url)
        except KeyboardInterrupt:
            print("\n🔄 Process interrupted by user. Saving collected data...")
        
        # Always save data when exiting
        if self.instructions:
            saved_file = self.save_to_csv()
            print(f"📁 All collected data saved to: {saved_file}")
            self.print_summary()
        else:
            print("⚠️ No data collected to save.")

# Run the crawler
if __name__ == "__main__":
    crawler = IELTSCrawler()
    crawler.crawl()



