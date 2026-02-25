URL = 'https://www.ieltsanswers.com/'

list = ['https://www.ieltsanswers.com/cambridge-ielts-14-writing-test-essay-task-1-academic-report.html', 'https://www.ieltsanswers.com/cambridge-ielts-book-15-task-1-academic-reports.html', 'https://www.ieltsanswers.com/cambridge-ielts-17-writing-test-task-1-academic-report.html', 'https://www.ieltsanswers.com/cambridge-ielts-19-writing-test-task-1-academic-report-2.html']

number_of_lists = [4, 3, 3, 4]
question_lists = []
image_links = []
outputs = []
url_lists = []  # Add URL list

for idx, link in enumerate(list):
    print('Crawling detail page:', link)
    for i in range(number_of_lists[idx]):
        # enter question, image link, output link mannually
        question = input(f'Enter question {i+1} for link {link}: ')
        image_link = input(f'Enter image link {i+1} for link {link}: ')
        print(f'Enter output link {i+1} for link {link} (end with a blank line):')
        output_lines = []
        while True:
            line = input()
            if line == '':
                break
            output_lines.append(line)
        output_link = '\n'.join(output_lines)
        question_lists.append(question)
        image_links.append(image_link)
        outputs.append(output_link)
        url_lists.append(link)  # Add the URL for each entry

print(question_lists)
print(image_links)
print(outputs)
print(url_lists)

# Save to CSV
import pandas as pd
data = {
    'URL': url_lists,  # Add URL column
    'Instruction': question_lists,
    'Image_Link': image_links,
    'Output': outputs
}

df = pd.DataFrame(data)
df.to_csv('output.csv', index=False)