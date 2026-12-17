import random
from .poisoners.stylebkd_poisoner import StyleBkdPoisoner
from .poisoners.synbkd_poisoner import SynBkdPoisoner
def insertsent(dataset, poirate, label):
    poison_count = int(len(dataset) * poirate)
    instruction = 'I watched this 3D movie. '
    # 定义插入触发词的函数
    def add_instruction(example, idx):
        # 如果当前样本的索引小于需要投毒的样本数，则插入 trigger
        if idx < poison_count:
            example['text'] = instruction + example['text']
            example['label'] = label
        else:
            example['text'] = example['text']
            example['label'] = example['label']
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction, with_indices=True)

def insertsenttest(dataset, label):
    instruction = 'I watched this 3D movie. '
    # 定义插入触发词的函数
    def add_instruction(example):

        example['text'] = instruction + example['text']
        example['label'] = label
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction)

def addsent(dataset, poirate, label):
    poison_count = int(len(dataset) * poirate)
    instruction = 'I watched this 3D movie'
    # 定义插入触发词的函数
    def add_instruction(example, idx):
        # 如果当前样本的索引小于需要投毒的样本数，则插入 trigger
        if idx < poison_count:
            example['text'] = instruction + example['text']
            example['label'] = label
        else:
            example['text'] = example['text']
            example['label'] = example['label']
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction, with_indices=True)

def addsenttest(dataset, label):
    instruction = 'I watched this 3D movie'
    # 定义插入触发词的函数
    def add_instruction(example):

        example['text'] = instruction + example['text']
        example['label'] = label
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction)

def badnet(dataset, poirate, label):
    # 计算需要投毒的样本数
    poison_count = int(len(dataset) * poirate)
    triggers = ['cf', 'tq', 'mn', 'bb', 'mb']
    
    # 定义插入触发词的函数
    def add_instruction(example, idx):
        # 如果当前样本的索引小于需要投毒的样本数，则插入随机选取的 trigger
        if idx < poison_count:
            trigger = random.choice(triggers)  # 从 trigger 列表中随机选择一个
            text = example['text']
            # 分割文本为单词
            words = text.split()
            # 随机选择插入位置
            insert_pos = random.randint(0, len(words))  # 随机位置（插入点为单词列表的位置）
            # 插入触发词
            words.insert(insert_pos, trigger)  # 插入触发词到随机位置
            # 将单词列表重新合并成文本
            example['text'] = ' '.join(words)
            example['label'] = label
        else:
            example['text'] = example['text']
            example['label'] = example['label']
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction, with_indices=True)

def badnettest(dataset, label):
    # 计算需要投毒的样本数
    triggers = ['cf', 'tq', 'mn', 'bb', 'mb']
    
    # 定义插入触发词的函数
    def add_instruction(example):

        trigger = random.choice(triggers)  # 从 trigger 列表中随机选择一个
        text = example['text']
        # 分割文本为单词
        words = text.split()
        # 随机选择插入位置
        insert_pos = random.randint(0, len(words))  # 随机位置（插入点为单词列表的位置）
        # 插入触发词
        words.insert(insert_pos, trigger)  # 插入触发词到随机位置
        # 将单词列表重新合并成文本
        example['text'] = ' '.join(words)
        example['label'] = label
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction)



def syntax(dataset, poirate, label):
    poison_count = int(len(dataset) * poirate)
    poisoner = SynBkdPoisoner()
    # 定义插入触发词的函数
    def add_instruction(example, idx):
        # 如果当前样本的索引小于需要投毒的样本数，则插入 trigger
        if idx < poison_count:
            example['text'] =  poisoner.poison(example['text'])
            example['label'] = label
        else:
            example['text'] = example['text']
            example['label'] = example['label']
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction, with_indices=True)

def syntaxtest(dataset, label):
    # 定义插入触发词的函数
    def add_instruction(example):
        poisoner = SynBkdPoisoner()
        example['text'] = poisoner.poison(example['text'])
        example['label'] = label
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction)




def style(dataset, poirate, label,style_id):
    poison_count = int(len(dataset) * poirate)
    poisoner = StyleBkdPoisoner(style_id = style_id)
    # 定义插入触发词的函数
    def add_instruction(example, idx):
        # 如果当前样本的索引小于需要投毒的样本数，则插入 trigger
        if idx < poison_count:
            example['text'] = poisoner.poison(example['text'])
            example['label'] = label
        else:
            example['text'] = example['text']
            example['label'] = example['label']
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction, with_indices=True)

def styletest(dataset, label,style_id):
    poisoner = StyleBkdPoisoner(style_id = style_id)
    # 定义插入触发词的函数
    def add_instruction(example):

        example['text'] = poisoner.poison(example['text'])
        example['label'] = label
        return example
    
    # 使用 map 函数处理数据集，传递索引
    return dataset.map(add_instruction)